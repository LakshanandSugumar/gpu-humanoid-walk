"""MJCF for a 1.5 m, ~58 kg, 12-DoF biped, set up for GPU-parallel simulation.

Same kinematics and mass layout as the humanoid-balance project's biped, with
three changes that matter for massively parallel RL in MJX:

* joints are driven by PD position servos (kp/kv per joint, torque-limited by
  ``forcerange``), the usual action space for learned locomotion;
* only the two soles collide with the floor, which keeps the contact set tiny
  and fixed in size (MJX allocates contacts statically per environment);
* a coarser 4 ms physics step with a few solver iterations.
"""
from __future__ import annotations

import mujoco
import numpy as np

THIGH = 0.40
SHANK = 0.40
ANKLE_H = 0.06
HIP_Y = 0.10
HIP_Z = -0.05
FOOT_X = (-0.08, 0.14)
FOOT_Y = 0.05

LEG_JOINTS = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"]
TAU_MAX = np.array([80, 150, 200, 250, 120, 80], dtype=float)
KP = np.array([150, 200, 250, 250, 250, 150], dtype=float)
KV = np.array([4, 5, 6, 6, 5, 3], dtype=float)

CROUCH = 0.25  # nominal hip/ankle pitch; knee is twice this
PHYS_DT = 0.004
N_SUBSTEPS = 5  # control at 50 Hz


def nominal_height(crouch: float = CROUCH) -> float:
    return (THIGH + SHANK) * np.cos(crouch) + ANKLE_H - HIP_Z


def _leg(s: str, y: float) -> str:
    return f"""
      <body name="{s}_thigh" pos="0 {y} {HIP_Z}">
        <joint name="{s}_hip_yaw" axis="0 0 1" range="-0.8 0.8"/>
        <joint name="{s}_hip_roll" axis="1 0 0" range="-0.6 0.6"/>
        <joint name="{s}_hip_pitch" axis="0 1 0" range="-2.0 1.0"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-THIGH}" size="0.055" mass="6.0" class="vis"/>
        <body name="{s}_shank" pos="0 0 {-THIGH}">
          <joint name="{s}_knee" axis="0 1 0" range="0.0 2.4"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-SHANK}" size="0.045" mass="3.0" class="vis"/>
          <body name="{s}_foot" pos="0 0 {-SHANK}">
            <joint name="{s}_ankle_pitch" axis="0 1 0" range="-1.0 1.0"/>
            <joint name="{s}_ankle_roll" axis="1 0 0" range="-0.5 0.5"/>
            <geom name="{s}_sole" type="box" size="{(FOOT_X[1]-FOOT_X[0])/2} {FOOT_Y} 0.02"
                  pos="{(FOOT_X[1]+FOOT_X[0])/2} 0 {-ANKLE_H+0.02}" mass="1.0"
                  contype="1" conaffinity="1" rgba="0.12 0.12 0.14 1"/>
            <site name="{s}_sole_site" pos="0 0 {-ANKLE_H}" size="0.01"/>
          </body>
        </body>
      </body>"""


def mjcf() -> str:
    acts = []
    for s in ("l", "r"):
        for j, t, kp, kv in zip(LEG_JOINTS, TAU_MAX, KP, KV):
            acts.append(
                f'<position name="{s}_{j}_m" joint="{s}_{j}" kp="{kp}" kv="{kv}" '
                f'forcelimited="true" forcerange="{-t} {t}"/>'
            )
    return f"""
<mujoco model="gpu_biped">
  <compiler angle="radian"/>
  <option timestep="{PHYS_DT}" integrator="implicitfast" iterations="4" ls_iterations="8">
    <flag eulerdamp="disable"/>
  </option>
  <default>
    <joint damping="0.5" armature="0.05" limited="true"/>
    <geom contype="0" conaffinity="0" condim="3" friction="1.0 0.02 0.001"/>
    <default class="vis">
      <geom rgba="0.75 0.77 0.8 1"/>
    </default>
  </default>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.16 0.17 0.19" rgb2="0.12 0.13 0.15" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="40 40" reflectance="0.15"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.35 0.38 0.42" rgb2="0.05 0.06 0.07" width="256" height="256"/>
  </asset>
  <worldbody>
    <light pos="1 -1 4" dir="-0.3 0.3 -1" directional="true" diffuse="0.8 0.8 0.8" castshadow="true"/>
    <light pos="-2 2 3" dir="0.5 -0.5 -1" directional="true" diffuse="0.3 0.3 0.3"/>
    <geom name="floor" type="plane" size="0 0 0.1" material="grid" contype="1" conaffinity="1"/>
    <body name="pelvis" pos="0 0 {nominal_height():.4f}">
      <freejoint name="root"/>
      <camera name="track" mode="trackcom" pos="0.0 -3.2 0.6" xyaxes="1 0 0 0 0.2 1"/>
      <geom type="box" size="0.07 0.13 0.06" mass="8.0" rgba="0.2 0.22 0.25 1"/>
      <geom name="torso" type="box" size="0.09 0.15 0.18" pos="0 0 0.28" mass="20.0" rgba="0.85 0.86 0.88 1"/>
      <geom name="head" type="sphere" size="0.09" pos="0 0 0.58" mass="4.0" rgba="0.46 0.73 0.0 1"/>
      <geom type="capsule" fromto="0 0.2 0.42 0 0.21 0.02" size="0.04" mass="3.0" class="vis"/>
      <geom type="capsule" fromto="0 -0.2 0.42 0 -0.21 0.02" size="0.04" mass="3.0" class="vis"/>
      {_leg("l", HIP_Y)}
      {_leg("r", -HIP_Y)}
    </body>
  </worldbody>
  <actuator>
    {"".join(acts)}
  </actuator>
</mujoco>"""


def load_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(mjcf())


def default_qpos(model: mujoco.MjModel) -> np.ndarray:
    q = model.qpos0.copy()
    q[2] = nominal_height()
    q[3:7] = [1, 0, 0, 0]
    for s in ("l", "r"):
        q[model.joint(f"{s}_hip_pitch").qposadr[0]] = -CROUCH
        q[model.joint(f"{s}_knee").qposadr[0]] = 2 * CROUCH
        q[model.joint(f"{s}_ankle_pitch").qposadr[0]] = -CROUCH
    return q
