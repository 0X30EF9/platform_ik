"""Differential inverse kinematics for the fixed-base Leju dual-arm model.

Built on top of :class:`ik.velocity_ik.GeneralVelocityIK` while preserving full
backward compatibility with the original ``LJArmVelocityIK`` API.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import xml.etree.ElementTree as ET

from .config import LineTrackingConfig, VelocityIKConfig, leju_dual_arm_config
from .types import StraightLine, Twist, Vector, VelocityResult
from .velocity_ik import GeneralVelocityIK


class LJArmVelocityIK(GeneralVelocityIK):
    """Map measured joint positions and desired TCP twists to Leju arm velocities."""

    def __init__(
        self,
        urdf_path: str | Path | None = None,
        *,
        joint_velocity_scale: float = 0.05,
        horizon_s: float = 0.1,
        limit_mode: str = "scale",
        limit_tolerance: float = 0.0,
        line_config: LineTrackingConfig | None = None,
        angular_weight_m: float = 0.25,
        max_relative_twist_error: float = 0.02,
    ) -> None:
        robot_cfg = leju_dual_arm_config(urdf_path=urdf_path, use_urdf_tcp=True)

        # Preserve strict revolute check on the 14 Leju arm joints.
        xml_joints = ET.parse(robot_cfg.urdf_path).getroot().findall("joint")
        revolute = {j.get("name") for j in xml_joints if j.get("type") == "revolute"}
        for ee in robot_cfg.end_effectors:
            assert ee.active_joints is not None
            if not set(ee.active_joints) <= revolute:
                raise ValueError(
                    f"the URDF is missing the seven revolute joints of the {ee.name} arm"
                )

        vel_cfg = VelocityIKConfig(
            joint_velocity_scale=joint_velocity_scale,
            horizon_s=horizon_s,
            angular_weight_m=angular_weight_m,
            max_relative_twist_error=max_relative_twist_error,
            limit_mode=limit_mode,
            limit_tolerance=limit_tolerance,
        )
        eff_line_cfg = line_config or LineTrackingConfig(hold_when_stopped=False)
        super().__init__(
            robot_cfg,
            vel_cfg,
            eff_line_cfg,
            strict_urdf_check=True,
            require_all_full_model_joints=True,
        )

    def solve_velocity(
        self,
        positions: Mapping[str, float],
        *,
        left: Twist | None = None,
        right: Twist | None = None,
    ) -> VelocityResult:
        """Solve one or both arm twists with all other joints held at measured positions."""
        twists: dict[str, Twist] = {}
        if left is not None:
            twists["left"] = left
        if right is not None:
            twists["right"] = right
        if not twists:
            raise ValueError("supply a left or right twist")
        return self.solve(positions, twists)


__all__ = [
    "LJArmVelocityIK",
    "LineTrackingConfig",
    "StraightLine",
    "Twist",
    "Vector",
    "VelocityIKConfig",
    "VelocityResult",
]
