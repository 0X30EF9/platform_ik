"""7-archetype multi-robot URDF matrix and benchmark suite for platform_ik.

Generates pure-XML URDFs covering the major real-world robot morphologies:
  1. scara_4dof            : 4-DoF SCARA (3R + 1P Z) — 4D pos+yaw / 3D pos
  2. arm_5dof              : 5-DoF industrial/palletizing arm — 5D axis-free & 3D pos
  3. cobot_6dof            : 6-DoF offset-wrist cobot (UR/xArm style, full-turn joints)
  4. redundant_7dof        : 7-DoF cobot (Franka/iiwa style, asymmetric limits)
  5. mobile_prismatic_8dof : 2-DoF prismatic base (X + Z lift) + 6-DoF arm (m + rad)
  6. dual_arm_fixed_14dof  : Fixed-torso dual 7-DoF humanoid arms (decoupled groups)
  7. humanoid_waist_15dof  : Shared waist-yaw + dual 7-DoF arms (coupled group)

Benchmarks:
  - Core GeneralPositionIK + GeneralVelocityIK across all 7 archetypes
  - UniversalIKController across all 7 archetypes x all 4 control modes
    (position, velocity, delta_position, trajectory) with strict limit/vel/acc checks
  - Optional baseline comparison (--compare-baseline <json>)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from typing import Any

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ik import (
    ControlMode,
    EndEffectorConfig,
    GeneralPositionIK,
    GeneralVelocityIK,
    Pose,
    PositionIKConfig,
    RobotConfig,
    RobotControlSpec,
    RobotKinematics,
    Twist,
    UniversalIKController,
    VelocityIKConfig,
    infer_profile_from_urdf,
)
from ik.kinematics import base_yaw_residual_and_jac


ARCHETYPE_NAMES: tuple[str, ...] = (
    "scara_4dof",
    "arm_5dof",
    "cobot_6dof",
    "redundant_7dof",
    "mobile_prismatic_8dof",
    "dual_arm_fixed_14dof",
    "humanoid_waist_15dof",
)

CONTROL_MODES: tuple[str, ...] = (
    "position",
    "velocity",
    "delta_position",
    "trajectory",
)


@dataclass(frozen=True)
class ArchetypeSpec:
    """Metadata describing a synthetic robot archetype."""

    name: str
    description: str
    dof: int
    base_frame: str
    ee_frames: tuple[tuple[str, str], ...]
    nominal_positions: dict[str, float]
    default_task_mode: str
    custom_task_weights: tuple[float, ...] | None = None
    wrap_full_turn: bool = False
    is_coupled: bool = False
    has_prismatic: bool = False
    step_scale_rad: float = 0.25


# ---------------------------------------------------------------------------
# Pure-XML URDF generators (zero external dependencies)
# ---------------------------------------------------------------------------


def _urdf_scara_4dof() -> str:
    return """<?xml version="1.0"?>
<robot name="scara_4dof">
  <link name="base_link"/>
  <link name="l1"/>
  <link name="l2"/>
  <link name="l3"/>
  <link name="l4"/>
  <link name="tool0"/>
  <joint name="j1_shoulder" type="revolute">
    <parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.25" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.4" upper="2.4" effort="60" velocity="4.0"/>
  </joint>
  <joint name="j2_elbow" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0.35 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.6" upper="2.6" effort="40" velocity="5.0"/>
  </joint>
  <joint name="j3_quill_z" type="prismatic">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0.25 0 -0.05" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-0.25" upper="0.05" effort="120" velocity="1.2"/>
  </joint>
  <joint name="j4_wrist_yaw" type="revolute">
    <parent link="l3"/><child link="l4"/>
    <origin xyz="0 0 -0.05" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14159" upper="3.14159" effort="20" velocity="8.0"/>
  </joint>
  <joint name="flange_to_tool0" type="fixed">
    <parent link="l4"/><child link="tool0"/>
    <origin xyz="0 0 -0.04" rpy="0 0 0"/>
  </joint>
</robot>
"""


def _urdf_arm_5dof() -> str:
    return """<?xml version="1.0"?>
<robot name="arm_5dof">
  <link name="base_link"/>
  <link name="l1"/>
  <link name="l2"/>
  <link name="l3"/>
  <link name="l4"/>
  <link name="l5"/>
  <link name="tool0"/>
  <joint name="j1_base" type="revolute">
    <parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.15" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.0" upper="3.0" effort="80" velocity="3.0"/>
  </joint>
  <joint name="j2_shoulder" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0.10" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="80" velocity="3.0"/>
  </joint>
  <joint name="j3_elbow" type="revolute">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0 0 0.38" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.4" upper="2.4" effort="60" velocity="3.5"/>
  </joint>
  <joint name="j4_wrist_pitch" type="revolute">
    <parent link="l3"/><child link="l4"/>
    <origin xyz="0.32 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="30" velocity="4.0"/>
  </joint>
  <joint name="j5_wrist_roll" type="revolute">
    <parent link="l4"/><child link="l5"/>
    <origin xyz="0.08 0 0" rpy="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-3.14" upper="3.14" effort="20" velocity="5.0"/>
  </joint>
  <joint name="flange_to_tool0" type="fixed">
    <parent link="l5"/><child link="tool0"/>
    <origin xyz="0 0 0.10" rpy="0 0 0"/>
  </joint>
</robot>
"""


def _urdf_cobot_6dof() -> str:
    return """<?xml version="1.0"?>
<robot name="cobot_6dof">
  <link name="base_link"/>
  <link name="shoulder_link"/>
  <link name="upper_arm_link"/>
  <link name="forearm_link"/>
  <link name="wrist_1_link"/>
  <link name="wrist_2_link"/>
  <link name="wrist_3_link"/>
  <link name="tool0"/>
  <joint name="shoulder_pan_joint" type="revolute">
    <parent link="base_link"/><child link="shoulder_link"/>
    <origin xyz="0 0 0.1625" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-6.2831853" upper="6.2831853" effort="150" velocity="3.14"/>
  </joint>
  <joint name="shoulder_lift_joint" type="revolute">
    <parent link="shoulder_link"/><child link="upper_arm_link"/>
    <origin xyz="0 0.135 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-6.2831853" upper="6.2831853" effort="150" velocity="3.14"/>
  </joint>
  <joint name="elbow_joint" type="revolute">
    <parent link="upper_arm_link"/><child link="forearm_link"/>
    <origin xyz="0 -0.11 0.425" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-3.1415926" upper="3.1415926" effort="150" velocity="3.14"/>
  </joint>
  <joint name="wrist_1_joint" type="revolute">
    <parent link="forearm_link"/><child link="wrist_1_link"/>
    <origin xyz="0 0 0.392" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-6.2831853" upper="6.2831853" effort="28" velocity="6.28"/>
  </joint>
  <joint name="wrist_2_joint" type="revolute">
    <parent link="wrist_1_link"/><child link="wrist_2_link"/>
    <origin xyz="0 0.11 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-6.2831853" upper="6.2831853" effort="28" velocity="6.28"/>
  </joint>
  <joint name="wrist_3_joint" type="revolute">
    <parent link="wrist_2_link"/><child link="wrist_3_link"/>
    <origin xyz="0 0 0.095" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-6.2831853" upper="6.2831853" effort="28" velocity="6.28"/>
  </joint>
  <joint name="wrist_3_to_tool0" type="fixed">
    <parent link="wrist_3_link"/><child link="tool0"/>
    <origin xyz="0 0.085 0" rpy="-1.5707963 0 0"/>
  </joint>
</robot>
"""


def _urdf_redundant_7dof() -> str:
    return """<?xml version="1.0"?>
<robot name="redundant_7dof">
  <link name="base_link"/>
  <link name="link1"/><link name="link2"/><link name="link3"/>
  <link name="link4"/><link name="link5"/><link name="link6"/><link name="link7"/>
  <link name="tool0"/>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0.333" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.897" upper="2.897" effort="87" velocity="2.175"/>
  </joint>
  <joint name="joint2" type="revolute">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-1.763" upper="1.763" effort="87" velocity="2.175"/>
  </joint>
  <joint name="joint3" type="revolute">
    <parent link="link2"/><child link="link3"/>
    <origin xyz="0 0 0.316" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.897" upper="2.897" effort="87" velocity="2.175"/>
  </joint>
  <joint name="joint4" type="revolute">
    <parent link="link3"/><child link="link4"/>
    <origin xyz="0.0825 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-3.072" upper="-0.070" effort="87" velocity="2.175"/>
  </joint>
  <joint name="joint5" type="revolute">
    <parent link="link4"/><child link="link5"/>
    <origin xyz="-0.0825 0 0.384" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.897" upper="2.897" effort="12" velocity="2.610"/>
  </joint>
  <joint name="joint6" type="revolute">
    <parent link="link5"/><child link="link6"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-0.017" upper="3.752" effort="12" velocity="2.610"/>
  </joint>
  <joint name="joint7" type="revolute">
    <parent link="link6"/><child link="link7"/>
    <origin xyz="0.088 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.897" upper="2.897" effort="12" velocity="2.610"/>
  </joint>
  <joint name="link7_to_tool0" type="fixed">
    <parent link="link7"/><child link="tool0"/>
    <origin xyz="0 0 0.107" rpy="0 0 0"/>
  </joint>
</robot>
"""


def _urdf_mobile_prismatic_8dof() -> str:
    return """<?xml version="1.0"?>
<robot name="mobile_prismatic_8dof">
  <link name="base_link"/>
  <link name="rail_x_link"/>
  <link name="lift_z_link"/>
  <link name="arm_l1"/><link name="arm_l2"/><link name="arm_l3"/>
  <link name="arm_l4"/><link name="arm_l5"/><link name="arm_l6"/>
  <link name="tool0"/>
  <joint name="base_slide_x" type="prismatic">
    <parent link="base_link"/><child link="rail_x_link"/>
    <origin xyz="0 0 0.05" rpy="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-1.5" upper="1.5" effort="250" velocity="0.8"/>
  </joint>
  <joint name="base_lift_z" type="prismatic">
    <parent link="rail_x_link"/><child link="lift_z_link"/>
    <origin xyz="0 0 0.20" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="0.0" upper="0.60" effort="250" velocity="0.4"/>
  </joint>
  <joint name="arm_j1" type="revolute">
    <parent link="lift_z_link"/><child link="arm_l1"/>
    <origin xyz="0.10 0 0.15" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.8" upper="2.8" effort="60" velocity="3.0"/>
  </joint>
  <joint name="arm_j2" type="revolute">
    <parent link="arm_l1"/><child link="arm_l2"/>
    <origin xyz="0 0 0.08" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="60" velocity="3.0"/>
  </joint>
  <joint name="arm_j3" type="revolute">
    <parent link="arm_l2"/><child link="arm_l3"/>
    <origin xyz="0 0 0.35" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.4" upper="2.4" effort="40" velocity="3.5"/>
  </joint>
  <joint name="arm_j4" type="revolute">
    <parent link="arm_l3"/><child link="arm_l4"/>
    <origin xyz="0.30 0 0" rpy="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-3.14" upper="3.14" effort="25" velocity="4.0"/>
  </joint>
  <joint name="arm_j5" type="revolute">
    <parent link="arm_l4"/><child link="arm_l5"/>
    <origin xyz="0.08 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="20" velocity="4.0"/>
  </joint>
  <joint name="arm_j6" type="revolute">
    <parent link="arm_l5"/><child link="arm_l6"/>
    <origin xyz="0.06 0 0" rpy="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-3.14" upper="3.14" effort="15" velocity="5.0"/>
  </joint>
  <joint name="arm_flange_to_tool0" type="fixed">
    <parent link="arm_l6"/><child link="tool0"/>
    <origin xyz="0.06 0 0" rpy="0 0 0"/>
  </joint>
</robot>
"""


def _build_dual_7dof_humanoid_urdf(*, with_waist: bool) -> str:
    robot_name = "humanoid_waist_15dof" if with_waist else "dual_arm_fixed_14dof"
    parts = [
        f'<?xml version="1.0"?><robot name="{robot_name}">',
        '<link name="base_link"/><link name="torso_link"/><link name="head_link"/>',
    ]
    if with_waist:
        parts.append(
            '<joint name="waist_yaw" type="revolute">'
            '<parent link="base_link"/><child link="torso_link"/>'
            '<origin xyz="0 0 0.25" rpy="0 0 0"/><axis xyz="0 0 1"/>'
            '<limit lower="-1.2" upper="1.2" effort="100" velocity="2.0"/></joint>'
        )
    else:
        parts.append(
            '<joint name="torso_fixed" type="fixed">'
            '<parent link="base_link"/><child link="torso_link"/>'
            '<origin xyz="0 0 0.25" rpy="0 0 0"/></joint>'
        )
    # Unused head joint to validate auto-locking of non-EE branches.
    parts.append(
        '<joint name="head_yaw" type="revolute">'
        '<parent link="torso_link"/><child link="head_link"/>'
        '<origin xyz="0 0 0.35" rpy="0 0 0"/><axis xyz="0 0 1"/>'
        '<limit lower="-1.0" upper="1.0" effort="10" velocity="2.0"/></joint>'
    )
    for side, y_sign in (("left", 1.0), ("right", -1.0)):
        parent = "torso_link"
        specs = [
            (f"{side}_j1", (0.0, y_sign * 0.20, 0.20), "0 1 0", (-2.6, 2.6), 3.0),
            (f"{side}_j2", (0.0, y_sign * 0.04, 0.0), "1 0 0", (-2.2, 2.2), 3.0),
            (f"{side}_j3", (0.0, 0.0, -0.14), "0 0 1", (-2.6, 2.6), 3.5),
            (f"{side}_j4", (0.0, 0.0, -0.18), "0 1 0", (-2.4, 0.1), 3.5),
            (f"{side}_j5", (0.0, 0.0, -0.14), "0 0 1", (-2.6, 2.6), 4.0),
            (f"{side}_j6", (0.0, 0.0, -0.12), "0 1 0", (-2.0, 2.0), 4.0),
            (f"{side}_j7", (0.0, 0.0, -0.04), "1 0 0", (-2.6, 2.6), 4.5),
        ]
        for jname, xyz, axis, (lo, hi), vel in specs:
            child = f"{jname}_link"
            parts.append(
                f'<link name="{child}"/><joint name="{jname}" type="revolute">'
                f'<parent link="{parent}"/><child link="{child}"/>'
                f'<origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}" rpy="0 0 0"/><axis xyz="{axis}"/>'
                f'<limit lower="{lo}" upper="{hi}" effort="40" velocity="{vel}"/></joint>'
            )
            parent = child
        parts.append(
            f'<link name="{side}_tcp"/><joint name="{side}_tcp_fixed" type="fixed">'
            f'<parent link="{parent}"/><child link="{side}_tcp"/>'
            '<origin xyz="0 0 -0.08" rpy="0 0 0"/></joint>'
        )
    parts.append("</robot>")
    return "\n".join(parts) + "\n"


_URDF_BUILDERS = {
    "scara_4dof": _urdf_scara_4dof,
    "arm_5dof": _urdf_arm_5dof,
    "cobot_6dof": _urdf_cobot_6dof,
    "redundant_7dof": _urdf_redundant_7dof,
    "mobile_prismatic_8dof": _urdf_mobile_prismatic_8dof,
    "dual_arm_fixed_14dof": lambda: _build_dual_7dof_humanoid_urdf(with_waist=False),
    "humanoid_waist_15dof": lambda: _build_dual_7dof_humanoid_urdf(with_waist=True),
}


def get_archetype_specs() -> dict[str, ArchetypeSpec]:
    """Return metadata for all 7 robot archetypes."""
    dual_nom = {
        "left_j1": -0.35, "left_j2": 0.25, "left_j3": 0.15, "left_j4": -1.15,
        "left_j5": -0.20, "left_j6": 0.25, "left_j7": 0.0,
        "right_j1": -0.35, "right_j2": -0.25, "right_j3": -0.15, "right_j4": -1.15,
        "right_j5": 0.20, "right_j6": 0.25, "right_j7": 0.0,
    }
    return {
        "scara_4dof": ArchetypeSpec(
            name="scara_4dof",
            description="4-DoF SCARA (3R + 1P Z)",
            dof=4,
            base_frame="base_link",
            ee_frames=(("ee", "tool0"),),
            nominal_positions={
                "j1_shoulder": 0.30, "j2_elbow": 0.70, "j3_quill_z": -0.10, "j4_wrist_yaw": 0.0,
            },
            default_task_mode="position_yaw",
            has_prismatic=True,
        ),
        "arm_5dof": ArchetypeSpec(
            name="arm_5dof",
            description="5-DoF industrial/suction arm",
            dof=5,
            base_frame="base_link",
            ee_frames=(("ee", "tool0"),),
            nominal_positions={
                "j1_base": 0.20, "j2_shoulder": 0.40, "j3_elbow": 0.70,
                "j4_wrist_pitch": -0.50, "j5_wrist_roll": 0.30,
            },
            default_task_mode="axis_free",
        ),
        "cobot_6dof": ArchetypeSpec(
            name="cobot_6dof",
            description="6-DoF offset-wrist cobot (full-turn)",
            dof=6,
            base_frame="base_link",
            ee_frames=(("ee", "tool0"),),
            nominal_positions={
                "shoulder_pan_joint": 0.0, "shoulder_lift_joint": -0.80, "elbow_joint": 1.40,
                "wrist_1_joint": -0.60, "wrist_2_joint": 1.57, "wrist_3_joint": 0.0,
            },
            default_task_mode="pose",
            wrap_full_turn=True,
        ),
        "redundant_7dof": ArchetypeSpec(
            name="redundant_7dof",
            description="7-DoF redundant cobot (Franka/iiwa style)",
            dof=7,
            base_frame="base_link",
            ee_frames=(("ee", "tool0"),),
            nominal_positions={
                "joint1": 0.0, "joint2": -0.50, "joint3": 0.0, "joint4": -2.00,
                "joint5": 0.0, "joint6": 1.60, "joint7": 0.78,
            },
            default_task_mode="pose",
        ),
        "mobile_prismatic_8dof": ArchetypeSpec(
            name="mobile_prismatic_8dof",
            description="2P rail/lift + 6R arm (mixed m + rad)",
            dof=8,
            base_frame="base_link",
            ee_frames=(("ee", "tool0"),),
            nominal_positions={
                "base_slide_x": 0.0, "base_lift_z": 0.25,
                "arm_j1": 0.0, "arm_j2": 0.40, "arm_j3": 0.90,
                "arm_j4": 0.0, "arm_j5": -0.50, "arm_j6": 0.0,
            },
            default_task_mode="pose",
            has_prismatic=True,
        ),
        "dual_arm_fixed_14dof": ArchetypeSpec(
            name="dual_arm_fixed_14dof",
            description="Fixed-torso dual 7-DoF humanoid arms",
            dof=14,
            base_frame="base_link",
            ee_frames=(("left", "left_tcp"), ("right", "right_tcp")),
            nominal_positions=dict(dual_nom),
            default_task_mode="pose",
            is_coupled=False,
        ),
        "humanoid_waist_15dof": ArchetypeSpec(
            name="humanoid_waist_15dof",
            description="Shared waist-yaw + dual 7-DoF arms",
            dof=15,
            base_frame="base_link",
            ee_frames=(("left", "left_tcp"), ("right", "right_tcp")),
            nominal_positions={"waist_yaw": 0.0, **dual_nom},
            default_task_mode="pose",
            is_coupled=True,
        ),
    }


def generate_archetype_urdf_xml(name: str) -> str:
    """Return the pure-XML URDF string for an archetype."""
    if name not in _URDF_BUILDERS:
        raise ValueError(f"Unknown archetype '{name}'. Available: {ARCHETYPE_NAMES}")
    return _URDF_BUILDERS[name]()


def write_archetype_urdf(name: str, directory: Path) -> Path:
    """Write the archetype URDF into ``directory`` and return its path."""
    path = directory / f"{name}.urdf"
    path.write_text(generate_archetype_urdf_xml(name), encoding="utf-8")
    return path


def build_robot_config(
    spec: ArchetypeSpec,
    urdf_path: Path,
    *,
    task_mode: str | None = None,
    task_weights: tuple[float, ...] | None = None,
) -> RobotConfig:
    """Build a RobotConfig for ``spec``, setting task_mode/task_weights."""
    ees = []
    for ee_name, frame_name in spec.ee_frames:
        kwargs: dict[str, Any] = {"name": ee_name, "frame_name": frame_name}
        if task_weights is not None:
            kwargs["task_weights"] = task_weights
        elif task_mode is not None:
            kwargs["task_mode"] = task_mode
        ees.append(EndEffectorConfig(**kwargs))

    return RobotConfig(
        urdf_path=urdf_path,
        end_effectors=tuple(ees),
        base_frame=spec.base_frame,
        nominal_positions=spec.nominal_positions,
    )


# ---------------------------------------------------------------------------
# Deterministic benchmark case generation
# ---------------------------------------------------------------------------


def _sample_workspace_cases(
    spec: ArchetypeSpec,
    kin: RobotKinematics,
    count: int,
    *,
    seed: int,
) -> list[tuple[np.ndarray, dict[str, Pose], np.ndarray]]:
    """Generate deterministic (q_init, target_poses, q_goal) tuples inside limits."""
    rng = np.random.default_rng(seed)
    low, high = kin.lower_limits, kin.upper_limits
    q_nom = kin.nominal_q
    span = high - low

    # Perturbation amplitudes: prismatic joints in meters, revolute in radians.
    is_rev = kin.revolute_mask
    init_amp = np.where(is_rev, np.minimum(0.55, 0.30 * span), np.minimum(0.20, 0.30 * span))
    delta_amp = np.where(is_rev, np.minimum(0.55, 0.30 * span), np.minimum(0.22, 0.30 * span))

    # Keep small safety margin inside hard limits so targets are strictly feasible.
    margin = np.where(is_rev, 0.05, 0.01)
    safe_lo = np.minimum(low + margin, q_nom)
    safe_hi = np.maximum(high - margin, q_nom)

    cases: list[tuple[np.ndarray, dict[str, Pose], np.ndarray]] = []
    for _ in range(count):
        q_init = np.clip(q_nom + rng.uniform(-init_amp, init_amp), safe_lo, safe_hi)
        # Keep SCARA elbow away from exact 0 singularity.
        if spec.name == "scara_4dof" and abs(q_init[1]) < 0.25:
            q_init[1] = math.copysign(0.45, q_init[1] if q_init[1] != 0 else 1.0)
        q_goal = np.clip(q_init + rng.uniform(-delta_amp, delta_amp), safe_lo, safe_hi)
        if spec.name == "scara_4dof" and abs(q_goal[1]) < 0.25:
            q_goal[1] = math.copysign(0.45, q_goal[1] if q_goal[1] != 0 else 1.0)
        targets = kin.forward_kinematics(q_goal)

        # Inject realistic unachievable-DoF perturbations for under-actuated robots:
        # - scara_4dof: horizontal tilt (zero Z rotation component) that 4D/3D ignores.
        # - arm_5dof: random spin around tool-Z axis that 5D axis-free ignores.
        if spec.name == "scara_4dof":
            tilt_axis = rng.uniform(-0.25, 0.25, size=2)
            r_tilt = pin.exp3(np.array([tilt_axis[0], tilt_axis[1], 0.0]))
            pose = targets["ee"]
            targets["ee"] = Pose(pose.position, pose.rotation @ r_tilt)
        elif spec.name == "arm_5dof":
            spin_z = float(rng.uniform(-1.2, 1.2))
            if abs(spin_z) < 0.25:
                spin_z = math.copysign(0.5, spin_z if spin_z != 0.0 else 1.0)
            r_spin = pin.exp3(np.array([0.0, 0.0, spin_z]))
            pose = targets["ee"]
            targets["ee"] = Pose(pose.position, pose.rotation @ r_spin)

        cases.append((q_init, targets, q_goal))
    return cases


def _eval_position_case(
    kin: RobotKinematics,
    q_init: np.ndarray,
    targets: dict[str, Pose],
    q_sol: np.ndarray,
    *,
    task_mode: str,
) -> tuple[float, float, float, int]:
    """Return (pos_err_m, ori_err_rad, max_jump, limit_violations)."""
    actual = kin.forward_kinematics(q_sol)
    pos_err = max(float(np.linalg.norm(actual[k].position - p.position)) for k, p in targets.items())

    ori_errs = []
    for k, p in targets.items():
        if task_mode == "position_only":
            ori_errs.append(0.0)
        elif task_mode == "axis_free":
            z_cur = actual[k].rotation[:, 2]
            z_tgt = p.rotation[:, 2]
            cos_a = float(np.clip(np.dot(z_cur, z_tgt), -1.0, 1.0))
            ori_errs.append(math.acos(cos_a))
        elif task_mode == "position_yaw":
            yaw_err, _ = base_yaw_residual_and_jac(actual[k].rotation, p.rotation)
            ori_errs.append(abs(yaw_err))
        else:
            ori_errs.append(float(np.linalg.norm(pin.log3(p.rotation @ actual[k].rotation.T))))
    ori_err = max(ori_errs) if ori_errs else 0.0

    tol = 1e-6
    limit_viol = int(
        np.any(q_sol < kin.lower_limits - tol) or np.any(q_sol > kin.upper_limits + tol)
    )
    max_jump = float(np.max(np.abs(q_sol - q_init)))
    return pos_err, ori_err, max_jump, limit_viol


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ArchetypeBenchResult:
    archetype: str
    dof: int
    task_mode: str
    cases: int
    pos_success_rate: float
    pos_p50_ms: float
    pos_p95_ms: float
    pos_max_err_mm: float
    ori_max_err_deg: float
    max_joint_jump: float
    limit_violations: int
    vel_success_rate: float
    vel_p50_ms: float
    vel_p95_ms: float
    vel_limit_violations: int


@dataclass
class ControlModeBenchResult:
    archetype: str
    dof: int
    mode: str
    cases: int
    success_rate: float
    p50_ms: float
    p95_ms: float
    max_jump: float
    limit_violations: int
    vel_violations: int
    acc_violations: int


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------


def benchmark_archetype_core(
    spec: ArchetypeSpec,
    tmp_dir: Path,
    *,
    num_cases: int = 40,
    seed: int = 2026,
    use_task_modes: bool = True,
) -> ArchetypeBenchResult:
    """Benchmark GeneralPositionIK + GeneralVelocityIK on a single archetype."""
    urdf_path = write_archetype_urdf(spec.name, tmp_dir)

    if use_task_modes:
        cfg = build_robot_config(spec, urdf_path, task_mode=spec.default_task_mode)
        effective_mode = spec.default_task_mode
    else:
        cfg = build_robot_config(spec, urdf_path, task_mode="pose")
        effective_mode = "pose_6d_legacy"

    pos_cfg = PositionIKConfig(wrap_full_turn_joints=spec.wrap_full_turn)
    kin = RobotKinematics(cfg)
    pos_ik = GeneralPositionIK(cfg, pos_cfg, kinematics=kin)
    vel_ik = GeneralVelocityIK(
        cfg,
        VelocityIKConfig(joint_velocity_scale=0.5, limit_mode="qp"),
        kinematics=kin,
    )

    cases = _sample_workspace_cases(spec, kin, num_cases, seed=seed + spec.dof * 17)

    # Warmup once outside timing.
    pos_ik.solve(cases[0][1], q_init=cases[0][0])

    pos_times = np.empty(num_cases, dtype=float)
    pos_passed = 0
    max_pos_m = 0.0
    max_ori_rad = 0.0
    max_jump = 0.0
    limit_viols = 0

    for i, (q_init, targets, _) in enumerate(cases):
        t0 = perf_counter()
        res = pos_ik.solve(targets, q_init=q_init)
        pos_times[i] = (perf_counter() - t0) * 1000.0

        pe, oe, jmp, lv = _eval_position_case(
            kin, q_init, targets, res.q, task_mode=effective_mode
        )
        limit_viols += lv
        max_pos_m = max(max_pos_m, pe)
        max_ori_rad = max(max_ori_rad, oe)
        max_jump = max(max_jump, jmp)
        if res.success:
            pos_passed += 1

    # Velocity IK benchmark on achievable twists sampled from the Jacobian at q_init.
    rng_v = np.random.default_rng(seed + 999 + spec.dof)
    vel_times = np.empty(num_cases, dtype=float)
    vel_passed = 0
    vel_viols = 0
    v_cap = kin.velocity_limits * vel_ik.velocity_config.joint_velocity_scale

    # Warmup velocity IK once.
    q0 = cases[0][0]
    vel_ik.solve(kin.q_to_dict(q0), {ee: Twist((0.01, 0.0, 0.0)) for ee, _ in spec.ee_frames})

    for i, (q_init, _, _) in enumerate(cases):
        dq_ref = rng_v.uniform(-0.15, 0.15, size=kin.nv) * v_cap
        twists: dict[str, Twist] = {}
        for ee_name, _ in spec.ee_frames:
            _, jac = kin.pose_and_jacobian_in_base(q_init, ee_name, v_indices=np.arange(kin.nv))
            tw = jac @ dq_ref
            if effective_mode == "position_only":
                twists[ee_name] = Twist(tuple(float(x) for x in tw[:3]), (0.0, 0.0, 0.0))
            elif effective_mode == "position_yaw":
                twists[ee_name] = Twist(tuple(float(x) for x in tw[:3]), (0.0, 0.0, float(tw[5])))
            else:
                twists[ee_name] = Twist(
                    tuple(float(x) for x in tw[:3]),
                    tuple(float(x) for x in tw[3:]),
                )
        q_dict = kin.q_to_dict(q_init)
        t0 = perf_counter()
        vres = vel_ik.solve(q_dict, twists)
        vel_times[i] = (perf_counter() - t0) * 1000.0
        if vres.success:
            vel_passed += 1
        dq_out = np.array([vres.joint_velocities_rad_s[n] for n in kin.active_joint_names], dtype=float)
        if not np.isfinite(dq_out).all() or np.any(np.abs(dq_out) > v_cap + 1e-6):
            vel_viols += 1

    p50, p95 = np.percentile(pos_times, [50, 95])
    vp50, vp95 = np.percentile(vel_times, [50, 95])
    return ArchetypeBenchResult(
        archetype=spec.name,
        dof=spec.dof,
        task_mode=effective_mode,
        cases=num_cases,
        pos_success_rate=pos_passed / num_cases,
        pos_p50_ms=float(p50),
        pos_p95_ms=float(p95),
        pos_max_err_mm=max_pos_m * 1000.0,
        ori_max_err_deg=math.degrees(max_ori_rad),
        max_joint_jump=max_jump,
        limit_violations=limit_viols,
        vel_success_rate=vel_passed / num_cases,
        vel_p50_ms=float(vp50),
        vel_p95_ms=float(vp95),
        vel_limit_violations=vel_viols,
    )


def benchmark_archetype_control_modes(
    spec: ArchetypeSpec,
    tmp_dir: Path,
    *,
    num_cases: int = 20,
    seed: int = 2026,
) -> list[ControlModeBenchResult]:
    """Benchmark all 4 UniversalIKController modes across one archetype."""
    urdf_path = write_archetype_urdf(spec.name, tmp_dir)
    ee_map = {ee_name: frame_name for ee_name, frame_name in spec.ee_frames}
    dt = 0.02

    profile = infer_profile_from_urdf(
        urdf_path,
        base_frame=spec.base_frame,
        ee_frames=ee_map,
        nominal_positions=spec.nominal_positions,
        control_dt=dt,
    )
    ctrl = profile.create_controller()
    kin = ctrl.kinematics
    safety = ctrl.safety
    cases = _sample_workspace_cases(spec, kin, num_cases, seed=seed + 500 + spec.dof * 13)
    tol = 1e-6

    results: list[ControlModeBenchResult] = []

    # 1. Position mode (stateful safety-guarded tracking)
    times = np.empty(num_cases, dtype=float)
    passed = lim_v = vel_v = acc_v = 0
    max_jmp = 0.0
    for i, (q_init, targets, _) in enumerate(cases):
        ctrl.reset(q_init)
        v_prev = ctrl.state_v
        t0 = perf_counter()
        cmd = ctrl.step(mode=ControlMode.POSITION, targets=targets, dt=dt)
        times[i] = (perf_counter() - t0) * 1000.0
        if cmd.success:
            passed += 1
        max_jmp = max(max_jmp, float(np.max(np.abs(cmd.dq))))
        if not np.isfinite(cmd.q).all() or np.any(cmd.q < safety.lower_limits - tol) or np.any(cmd.q > safety.upper_limits + tol):
            lim_v += 1
        if np.any(np.abs(cmd.qd) > safety.max_velocities + tol):
            vel_v += 1
        if np.any(np.abs(cmd.qd - v_prev) / dt > safety.max_accelerations + 1e-4):
            acc_v += 1
    p50, p95 = np.percentile(times, [50, 95])
    results.append(
        ControlModeBenchResult(
            spec.name, spec.dof, "position", num_cases,
            passed / num_cases, float(p50), float(p95), max_jmp, lim_v, vel_v, acc_v,
        )
    )

    # 2. Velocity mode (pose-error servoing with automatic task_mode masking)
    times = np.empty(num_cases, dtype=float)
    passed = lim_v = vel_v = acc_v = 0
    max_jmp = 0.0
    for i, (q_init, targets, _) in enumerate(cases):
        ctrl.reset(q_init)
        v_prev = ctrl.state_v
        t0 = perf_counter()
        cmd = ctrl.step(mode=ControlMode.VELOCITY, targets=targets, dt=dt)
        times[i] = (perf_counter() - t0) * 1000.0
        if cmd.success:
            passed += 1
        max_jmp = max(max_jmp, float(np.max(np.abs(cmd.dq))))
        if not np.isfinite(cmd.q).all() or np.any(cmd.q < safety.lower_limits - tol) or np.any(cmd.q > safety.upper_limits + tol):
            lim_v += 1
        if np.any(np.abs(cmd.qd) > safety.max_velocities + tol):
            vel_v += 1
        if np.any(np.abs(cmd.qd - v_prev) / dt > safety.max_accelerations + 1e-4):
            acc_v += 1
    p50, p95 = np.percentile(times, [50, 95])
    results.append(
        ControlModeBenchResult(
            spec.name, spec.dof, "velocity", num_cases,
            passed / num_cases, float(p50), float(p95), max_jmp, lim_v, vel_v, acc_v,
        )
    )

    # 3. Delta-position mode (bounded incremental teleop deltas)
    times = np.empty(num_cases, dtype=float)
    passed = lim_v = vel_v = acc_v = 0
    max_jmp = 0.0
    for i, (q_init, targets, _) in enumerate(cases):
        ctrl.reset(q_init)
        v_prev = ctrl.state_v
        t0 = perf_counter()
        cmd = ctrl.step(mode=ControlMode.DELTA_POSITION, targets=targets, dt=dt)
        times[i] = (perf_counter() - t0) * 1000.0
        if cmd.success:
            passed += 1
        max_jmp = max(max_jmp, float(np.max(np.abs(cmd.dq))))
        if not np.isfinite(cmd.q).all() or np.any(cmd.q < safety.lower_limits - tol) or np.any(cmd.q > safety.upper_limits + tol):
            lim_v += 1
        if np.any(np.abs(cmd.qd) > safety.max_velocities + tol):
            vel_v += 1
        if np.any(np.abs(cmd.qd - v_prev) / dt > safety.max_accelerations + 1e-4):
            acc_v += 1
    p50, p95 = np.percentile(times, [50, 95])
    results.append(
        ControlModeBenchResult(
            spec.name, spec.dof, "delta_position", num_cases,
            passed / num_cases, float(p50), float(p95), max_jmp, lim_v, vel_v, acc_v,
        )
    )

    # 4. Trajectory mode (2-waypoint quintic smooth time-parameterized trajectory)
    traj_cases = max(4, num_cases // 2)
    times = np.empty(traj_cases, dtype=float)
    passed = lim_v = vel_v = acc_v = 0
    max_jmp = 0.0
    for i in range(traj_cases):
        q_init, wp1, _ = cases[i]
        _, wp2, _ = cases[(i + 1) % num_cases]
        ctrl.reset(q_init)
        t0 = perf_counter()
        cmd = ctrl.step(
            mode=ControlMode.TRAJECTORY,
            waypoints=[wp1, wp2],
            dt=dt,
            trajectory_profile="quintic",
        )
        times[i] = (perf_counter() - t0) * 1000.0
        if cmd.success and len(cmd.trajectory) >= 2:
            passed += 1
        for k, pt in enumerate(cmd.trajectory):
            if not np.isfinite(pt.q).all() or np.any(pt.q < safety.lower_limits - tol) or np.any(pt.q > safety.upper_limits + tol):
                lim_v += 1
                break
            if np.any(np.abs(pt.qd) > safety.max_velocities + 1e-4):
                vel_v += 1
                break
            if np.any(np.abs(pt.qdd) > safety.max_accelerations + 1e-3):
                acc_v += 1
                break
            if k > 0:
                max_jmp = max(max_jmp, float(np.max(np.abs(pt.q - cmd.trajectory[k - 1].q))))
    p50, p95 = np.percentile(times, [50, 95])
    results.append(
        ControlModeBenchResult(
            spec.name, spec.dof, "trajectory", traj_cases,
            passed / traj_cases, float(p50), float(p95), max_jmp, lim_v, vel_v, acc_v,
        )
    )

    return results


# ---------------------------------------------------------------------------
# Markdown formatting
# ---------------------------------------------------------------------------


def format_core_markdown_table(results: list[ArchetypeBenchResult]) -> str:
    lines = [
        "| Archetype | DoF | Mode | Pos Succ | Pos P50 (ms) | Pos P95 (ms) | Max Pos (mm) | Max Ori (deg) | Max Jump | Lim Viol | Vel Succ | Vel P50 (ms) | Vel P95 (ms) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r.archetype}` | {r.dof} | {r.task_mode} "
            f"| {r.pos_success_rate * 100:.1f}% | {r.pos_p50_ms:.2f} | {r.pos_p95_ms:.2f} "
            f"| {r.pos_max_err_mm:.4f} | {r.ori_max_err_deg:.4f} | {r.max_joint_jump:.3f} | {r.limit_violations} "
            f"| {r.vel_success_rate * 100:.1f}% | {r.vel_p50_ms:.2f} | {r.vel_p95_ms:.2f} |"
        )
    return "\n".join(lines)


def format_comparison_markdown_table(
    baseline: list[dict[str, Any]],
    after: list[ArchetypeBenchResult],
) -> str:
    base_by_name = {row["archetype"]: row for row in baseline}
    lines = [
        "| Archetype | DoF | Pos Succ (Base -> New) | Pos P50 ms (Base -> New) | Pos P95 ms (Base -> New) | Max Pos mm (Base -> New) | Max Ori deg (Base -> New) | Vel P50 ms (Base -> New) | Viol |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in after:
        b = base_by_name.get(r.archetype)
        if b is None:
            continue
        p50_speedup = b["pos_p50_ms"] / r.pos_p50_ms if r.pos_p50_ms > 0 else 0.0
        vel_speedup = b["vel_p50_ms"] / r.vel_p50_ms if r.vel_p50_ms > 0 else 0.0
        viols = r.limit_violations + r.vel_limit_violations
        lines.append(
            f"| `{r.archetype}` | {r.dof} "
            f"| {b['pos_success_rate']*100:.0f}% -> **{r.pos_success_rate*100:.0f}%** "
            f"| {b['pos_p50_ms']:.2f} -> **{r.pos_p50_ms:.2f}** ({p50_speedup:.2f}x) "
            f"| {b['pos_p95_ms']:.2f} -> **{r.pos_p95_ms:.2f}** "
            f"| {b['pos_max_err_mm']:.3f} -> **{r.pos_max_err_mm:.4f}** "
            f"| {b['ori_max_err_deg']:.2f} -> **{r.ori_max_err_deg:.4f}** "
            f"| {b['vel_p50_ms']:.2f} -> **{r.vel_p50_ms:.2f}** ({vel_speedup:.2f}x) "
            f"| {viols} |"
        )
    return "\n".join(lines)


def format_control_modes_markdown_table(results: list[ControlModeBenchResult]) -> str:
    lines = [
        "| Archetype | DoF | Control Mode | Succ | P50 (ms) | P95 (ms) | Max Step | Lim/Vel/Acc Viol |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r.archetype}` | {r.dof} | `{r.mode}` "
            f"| {r.success_rate * 100:.1f}% | {r.p50_ms:.2f} | {r.p95_ms:.2f} "
            f"| {r.max_jump:.4f} | {r.limit_violations}/{r.vel_violations}/{r.acc_violations} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=40, help="Core IK cases per archetype (default: 40)")
    parser.add_argument("--ctrl-cases", type=int, default=20, help="Control-mode cases per archetype (default: 20)")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    parser.add_argument("--save-json", type=Path, help="Save benchmark results JSON to this path")
    parser.add_argument("--compare-baseline", type=Path, help="Compare core results against saved baseline JSON")
    parser.add_argument("--legacy-mode", action="store_true", help="Force 6D pose mode on all archetypes")
    parser.add_argument("--skip-control-modes", action="store_true", help="Run only core IK benchmark")
    args = parser.parse_args()

    specs = get_archetype_specs()
    core_results: list[ArchetypeBenchResult] = []
    ctrl_results: list[ControlModeBenchResult] = []

    with tempfile.TemporaryDirectory(prefix="platform_ik_bench_") as tmp:
        tmp_dir = Path(tmp)
        for name in ARCHETYPE_NAMES:
            core_results.append(
                benchmark_archetype_core(
                    specs[name],
                    tmp_dir,
                    num_cases=args.cases,
                    seed=args.seed,
                    use_task_modes=not args.legacy_mode,
                )
            )
            if not args.skip_control_modes:
                ctrl_results.extend(
                    benchmark_archetype_control_modes(
                        specs[name],
                        tmp_dir,
                        num_cases=args.ctrl_cases,
                        seed=args.seed,
                    )
                )

    print("### Core Position IK & Velocity IK (7 Robot Archetypes)")
    print(format_core_markdown_table(core_results))

    if args.compare_baseline is not None and args.compare_baseline.is_file():
        baseline_raw = json.loads(args.compare_baseline.read_text(encoding="utf-8"))
        baseline_rows = baseline_raw["core"] if isinstance(baseline_raw, dict) else baseline_raw
        print("\n### Baseline vs Optimized Comparison")
        print(format_comparison_markdown_table(baseline_rows, core_results))

    if ctrl_results:
        print("\n### UniversalIKController (7 Archetypes x 4 Control Modes)")
        print(format_control_modes_markdown_table(ctrl_results))

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "core": [asdict(r) for r in core_results],
            "control_modes": [asdict(r) for r in ctrl_results],
        }
        args.save_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
