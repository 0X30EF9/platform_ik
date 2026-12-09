"""Decoupled ROS bridge adapter for Kuavo / Leju dual-arm control.

``roslibpy`` is imported lazily so offline IK computation and unit tests never
require ROS dependencies.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..config import PositionIKConfig, RobotConfig, leju_dual_arm_config
from ..position_ik import GeneralPositionIK
from ..types import IKResult, Pose


logger = logging.getLogger(__name__)


class KuavoROSController:
    """Solve dual-arm IK and safely stream target joint poses to Kuavo via rosbridge."""

    JOINT_LABELS = (
        "肩膀Pitch",
        "肩膀Roll",
        "肩膀Yaw",
        "肘部Pitch",
        "肘部Yaw",
        "腕部Pitch",
        "腕部Roll",
    )

    def __init__(
        self,
        ip: str | None = None,
        port: int | None = None,
        *,
        use_so: bool = False,
        backend: str = "lm",
        urdf_path: str | Path | None = None,
        robot_config: RobotConfig | None = None,
        connect: bool = True,
    ) -> None:
        self.host = ip or os.environ.get("KUAVO_ROS_HOST", "127.0.0.1")
        self.port = int(port if port is not None else os.environ.get("KUAVO_ROS_PORT", "9090"))
        self.client: Any = None
        self._publisher: Any = None

        cfg = robot_config or leju_dual_arm_config(urdf_path=urdf_path)
        ik_cfg = PositionIKConfig(backend="casadi" if use_so else backend, use_so=use_so)
        self.solver = GeneralPositionIK(cfg, ik_cfg)
        self.arm_ik = self.solver  # Backward-compatible attribute alias.
        self.joint_names = list(self.JOINT_LABELS)
        self.last_result: IKResult | None = None

        if connect:
            self.connect()

    def connect(self) -> None:
        try:
            import roslibpy
        except ImportError as exc:
            raise ImportError(
                "roslibpy is required for KuavoROSController; install it via `pip install roslibpy`"
            ) from exc

        self.client = roslibpy.Ros(host=self.host, port=self.port)
        self.client.run()
        logger.info("Connected to ROS bridge %s:%d (connected=%s)", self.host, self.port, self.client.is_connected)
        self._publisher = roslibpy.Topic(
            self.client, "/kuavo_arm_target_poses", "kuavo_msgs/armTargetPoses"
        )
        self._publisher.advertise()

    def close(self) -> None:
        if self._publisher is not None:
            try:
                self._publisher.unadvertise()
            finally:
                self._publisher = None
        if self.client is not None:
            try:
                self.client.terminate()
            finally:
                self.client = None

    def __enter__(self) -> KuavoROSController:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def ros_service_control_mode_choice(self, mode: int = 2) -> Any:
        if self.client is None:
            raise RuntimeError("ROS client is not connected")
        import roslibpy

        service = roslibpy.Service(
            self.client, "/arm_traj_change_mode", "kuavo_msgs/changeArmCtrlMode"
        )
        request = roslibpy.ServiceRequest({"control_mode": int(mode)})
        response = service.call(request)
        logger.info("Control mode %d response: %s", mode, response)
        return response

    def solve_ik(
        self,
        left_target: Any,
        right_target: Any,
        *,
        q_init: Any = None,
        max_iters: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve dual-arm IK and return (left_arm_rad, right_arm_rad)."""
        result = self.solver.solve(
            {"left": Pose.from_any(left_target), "right": Pose.from_any(right_target)},
            q_init=q_init,
            max_iterations=max_iters,
        )
        self.last_result = result
        left_arm = self.solver.get_ee_q(result.q, "left")
        right_arm = self.solver.get_ee_q(result.q, "right")
        return left_arm, right_arm

    @staticmethod
    def convert_arms_to_deg(
        left_arm_rad: np.ndarray, right_arm_rad: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return np.degrees(left_arm_rad), np.degrees(right_arm_rad)

    def publish_arm_joints(
        self,
        left_arm: np.ndarray,
        right_arm: np.ndarray,
        delay: float = 3.0,
        *,
        allow_unconverged: bool = False,
    ) -> None:
        """Publish 14 arm joint angles (degrees) via the persistent publisher."""
        if self._publisher is None or self.client is None:
            raise RuntimeError("ROS publisher is not connected")
        if not allow_unconverged and self.last_result is not None and not self.last_result.success:
            raise RuntimeError(
                f"Refusing to publish unconverged IK solution: {self.last_result.message}"
            )
        left_arr = np.asarray(left_arm, dtype=float).reshape(-1)
        right_arr = np.asarray(right_arm, dtype=float).reshape(-1)
        if not (np.isfinite(left_arr).all() and np.isfinite(right_arr).all()):
            raise ValueError("joint angles must be finite before publishing")

        msg = {
            "times": [float(delay)],
            "values": np.concatenate([left_arr, right_arr]).tolist(),
        }
        self._publisher.publish(msg)

    def format_joint_angles(self, left_arm: np.ndarray, right_arm: np.ndarray) -> str:
        lines = ["【左臂7关节角度】:"]
        for i, (name, angle) in enumerate(zip(self.joint_names, left_arm), 1):
            lines.append(f"  {i}. {name:8s}: {angle:7.4f} rad ({np.degrees(angle):7.2f}°)")
        lines.append("【右臂7关节角度】:")
        for i, (name, angle) in enumerate(zip(self.joint_names, right_arm), 1):
            lines.append(f"  {i}. {name:8s}: {angle:7.4f} rad ({np.degrees(angle):7.2f}°)")
        return "\n".join(lines)


# Backward-compatible alias for legacy imports.
UseIKMoveArm = KuavoROSController
