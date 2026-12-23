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
gpuwalk/terrain.py        procedural curriculum heightfield (rough, slopes, stairs, blocks) + JAX height sampling
gpuwalk/terrain_env.py    rough-terrain environment: height scan, terrain-relative rewards, level curriculum
scripts/terrain_eval.py   fall rate and distance on every terrain type and level
scripts/terrain_video.py  one clip per terrain type
scripts/crowd.py          2,048 independent simulations of one policy rendered in a single scene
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
# rough terrain (Warp backend)
python scripts/train.py --preset terrain --num-envs 2048 --total-steps 4e8 --impl warp --terrain
python scripts/terrain_eval.py results/terrain_policy.pkl
python scripts/terrain_video.py results/terrain_policy.pkl --levels 5,7,4,1,6
# 2,048 robots in one video (policy from the push-trained run)
python scripts/crowd.py runs/gpu2_robust/policy_best.pkl --num 2048 --video media/crowd_2048.mp4
```

`--impl warp` selects the MuJoCo Warp backend (NVIDIA Warp kernels). On the G14 it is
3-7x faster than the default JAX backend and trains the same policy in 8 minutes instead of 21;
recommended on NVIDIA GPUs.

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

### 2,048 robots walking together

[![2,048 independent simulations of the push-trained policy](media/crowd_2048.jpg)](media/crowd_2048.mp4)

[Video (20 s, 1080p)](media/crowd_2048.mp4). Every robot is its own MJX simulation of the
push-trained policy (run 2): its own random initial joint angles and velocities, its own gait
phase and, for the last 8 s, its own command. All 2,048 are stepped together with `jax.vmap`
on the RTX 4070 laptop GPU; they do not interact. For the video, each robot's pose is shifted
onto a 32 x 64 grid (2.6 m by 2.2 m spacing) and drawn into one MuJoCo scene, so where robots
overlap late in the clip they are passing through each other's space, not colliding.

| Time | Command | Falls |
|---|---|---|
| 0-6 s | stand still | 0 |
| 6-12 s | everyone walks forward at 0.8 m/s | 0 |
| 12-20 s | each robot: random forward/backward speed (-0.4 to 1.0 m/s), sidestep (±0.3 m/s) and turn rate (±0.8 rad/s) | 4 |

4 of 2,048 robots fell (0.2 %), all in the random-command segment; they are frozen where they
fell and drawn in red. No pushes and no observation noise. Simulating 2,048 robots for 20 s
(1,000 control steps, 5,000 physics steps each) took 25.9 s on the GPU with the JAX backend;
drawing the 600 frames took another 66 s.

```bash
python scripts/crowd.py runs/gpu2_robust/policy_best.pkl --num 2048 --video media/crowd_2048.mp4
```

### Push-recovery benchmark

`scripts/push_bench.py` gives each robot one horizontal velocity kick on the pelvis
after 2 s of standing or walking at 0.5 m/s, then watches for 4 s. It tests 8 directions
x 10 kick sizes (0.25-3 m/s) with 32 robots per cell, 5,120 episodes per policy, and
about 50 s per policy on the RTX 4070. No robot fell before its push. A policy "survives" a
kick if the fall rate is at most 5 % for that kick and every smaller one.

![Largest kick survived by direction](media/push_polar.png)

| Policy | Training pushes | Standing: mean largest kick | Walking 0.5 m/s | Fall rate at 1.5 m/s (walking) |
|---|---|---:|---:|---:|
| standard (`gpu1`) | 0.5 m/s every 5 s | 0.84 m/s | 0.84 m/s | 65 % |
| robust-push (`gpu2_robust`) | 1.0 m/s every 3 s | **1.59 m/s** | **1.66 m/s** | **1 %** |
| latest Warp run | 0.5 m/s every 5 s | 0.75 m/s | 0.78 m/s | 57 % |

- Training with stronger, more frequent pushes roughly **doubles** the kick the policy
  can take, in every direction.
- Pushes from behind (0 deg) are the easiest for every policy; side and diagonal-front
  pushes are the weakest.
- The two policies trained with the default pushes land within 0.1 m/s of each other,
  so the benchmark is repeatable across training runs.

```bash
python scripts/push_bench.py runs/gpu1/policy_best.pkl runs/gpu2_robust/policy_best.pkl \
    --labels standard robust-push --out results/push_bench
```

**Side by side** ([media/push_side_by_side.mp4](media/push_side_by_side.mp4)): both policies walk at
0.5 m/s from the same start and get the same 1.5 m/s sideways kick at t = 2 s. The standard policy
falls (frame held and dimmed); the robust one keeps walking. This is one trial, picked as the first
seed where the outcomes differed (seed 0: both stayed up). The fall rates above are the real comparison.

```bash
python scripts/push_video.py runs/gpu1/policy_best.pkl runs/gpu2_robust/policy_best.pkl \
    --labels standard robust --kick 1.5 --dir 90 --search 20 --video media/push_side_by_side.mp4
```

### Rough terrain: slopes, stairs, bumps and blocks

`python scripts/train.py --terrain` swaps the flat floor for one 92 m x 52 m heightfield laid out as a curriculum grid. There are 10 difficulty levels along x and 5 terrain types along y, on 8 m tiles:

| Type | Level 0 to level 9 |
| --- | --- |
| Rough | random 10 cm bumps, 0.5 to 6 cm high |
| Slope | pyramid, robot starts on top; 3 to 20 deg |
| Stairs down | stair pyramid, robot starts on top; risers 2 to 14 cm, 0.35 m treads |
| Stairs up | stair pit, robot starts at the bottom; same risers |
| Blocks | random flat blocks, ±1 to ±10 cm |

![terrain](media/terrain.gif)

Full video: [media/terrain.mp4](media/terrain.mp4)

The policy also gets a 9 x 5 height scan around the robot, 1.2 m by 0.6 m in the yaw frame, so the observation grows to 95 values. Foot clearance, foot contact, pelvis height and the fall check are all measured from the terrain under the robot. Each robot has a level. It moves up after an episode without a fall in which it walked at least 70 % of the path its commands asked for. It moves down if it falls or walks less than 40 %. Robots that clear level 9 restart at a random level.

**Result** (`results/terrain_eval/`): 40 robots per tile, 2,000 in total, walking forward at 0.6 m/s for 12 s from the tile centre in a random direction, with no pushes and no noise.

![fall rate](results/terrain_eval/fall_rate.png)

| Terrain | Handles (fall rate ≤ 12 %) | Breaks down |
| --- | --- | --- |
| Slope | up to 18 deg | 35 % falls at 20 deg |
| Blocks | up to ±7 cm | 50 % at ±9 cm |
| Rough | up to 3.6 cm | 72 % at 4.8 cm |
| Stairs down | up to 7.3 cm risers | 48 % at 10 cm |
| Stairs up | **only 2 to 3 cm risers** | see below |

Stairs up are the open problem. The fall rate there looks low, but from level 2 up the robot walks about 1 m and then stops at the first riser instead of climbing. It has learned to stand still rather than fall. Fixing this probably needs a foot-clearance term tied to the height scan and a level-up rule specific to the stairs tiles. That is the next run.

**Two things the twin had to get right first:**

1. **Box feet on a heightfield.** The first 400M-step run stayed at level 0, with two-thirds of episodes ending in a fall. To isolate the cause, the existing flat-ground policy (0 % falls on a plane) was run on a heightfield set completely flat: 64 % fell. Box-on-heightfield contacts in MJX behave differently from box-on-plane contacts. With each sole's collision replaced by four 1.5 cm spheres at its corners (same mass, same visual box), the flat policy falls 0 % on both the plane and the flat heightfield, and simulation is 60 % faster (123k to 198k steps/s).
2. **Turning commands and the curriculum.** The second run walked well (10 % falls) but its level never passed 0.2. The level-up rule compared straight-line displacement with the commanded distance, and a yaw command walks a curve, so displacement undercounted. Measuring the path length fixed it: the third run, warm-started from the second (`--init`), climbed to an average level of 6 within 150M steps.

Training: Warp backend, 2,048 robots, 400M steps (run 2) + 300M (run 3), 34 + 27 minutes on the RTX 4070 Laptop. Log: `results/terrain3_log.csv`, policy: `results/terrain_policy.pkl`.

### JAX vs MuJoCo Warp backend (same GPU, fans at max)

| Parallel robots | JAX env steps/s | Warp env steps/s | Warp speedup |
|---|---|---|---|
| 256 | 37,726 | 104,044 | 2.8x |
| 1,024 | 97,709 | 321,287 | 3.3x |
| 4,096 | 119,765 | 629,504 | 5.3x |
| 8,192 | 104,988 | 699,469 | 6.7x |

At 8,192 robots Warp simulates about 3.5 million physics steps per second, about
14,000x real time. Getting it running needed two things: reset environments are
merged with `mjx.Data.where` (Warp keeps one contact buffer shared by all robots,
which must not be selected per robot), and that buffer is sized for 8 contacts
per robot.

### Four training runs

| Run | Setup | Steps | Training time | Velocity tracking |
|---|---|---|---|---|
| 1 baseline | JAX, pushes up to 0.5 m/s every 5 s | 100M | 21.0 min | 0.84 |
| 2 robust | JAX, pushes up to 1.0 m/s every 3 s | 300M | 54.4 min | 0.77 (under harder pushes) |
| 3 second seed | as run 1, seed 1 | 100M | 20.3 min | 0.84 |
| 4 Warp | as run 1, `--impl warp` | 100M | **7.8 min** | 0.84 |

Runs 1 and 3 land on the same score, so the result repeats across seeds, and the
Warp run learns the same policy quality 2.7x faster end to end. None of the
run 2-4 policies fell in 8 playback tests of 10 s each (forward, backward,
turning, sidestep, each with and without pushes).

**Push recovery.** Share of robots that fell within 10 s while being kicked
every 3 s (5 commands x 256 robots per cell):

| Max push | Run 1 | Run 2 (robust) | Run 3 | Run 4 |
|---|---|---|---|---|
| 0.5 m/s | 0% | 0.1% | 1.7% | 1.6% |
| 1.0 m/s | 27.3% | **1.3%** | 29.8% | 35.3% |
| 1.5 m/s | 73.7% | **15.5%** | 74.5% | 79.6% |

Training against harder pushes cut falls at 1.0 m/s from about 30% to about 1%,
and still handles most 1.5 m/s kicks it never saw in training. Tour video of
the robust policy: [media/gpu2_robust_tour.mp4](media/gpu2_robust_tour.mp4).
Learning curves: [run 2](media/gpu2_robust_curves.png),
[run 3](media/gpu3_seed1_curves.png), [run 4](media/gpu4_warp_curves.png).

In run 2 the policy's exploration noise on the ankle-roll joints kept growing
after about 50M steps and reward flattened, so the best checkpoint is from 214M
steps. The trainer now caps the noise (`max_log_std`) for future long runs.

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
