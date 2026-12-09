"""Backward-compatible Leju dual-arm position IK wrapper (supports 4x4, Pose, and pos+quat).

Core solver logic now lives in :mod:`ik.position_ik` (:class:`GeneralPositionIK`)
and ROS communication is decoupled into :mod:`ik.adapters.kuavo_ros`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ik.adapters.kuavo_ros import KuavoROSController, UseIKMoveArm
from ik.config import PositionIKConfig, leju_dual_arm_config
from ik.position_ik import GeneralPositionIK
from ik.types import (
    IKResult,
    Pose,
    euler_to_homomat,
    euler_to_quaternion,
    quat_to_rot_matrix,
)


class LJArmIK:
    """Leju dual-arm position IK powered by :class:`GeneralPositionIK`.

    Improvements over the legacy implementation:
    - Defaults to the fast pure-Pinocchio analytical LM backend (~1 ms) while still
      supporting ``backend="casadi"`` and hashed ``.so`` export.
    - Uses URDF end-effector frames (``zarm_l7_end_effector`` / ``zarm_r7_end_effector``)
      by default so position IK and velocity IK share the exact same TCP definition
      (set ``use_urdf_tcp=False`` only if legacy wrist-joint origin is required).
    - Accepts 4x4 matrices, ``{'pos', 'quat'}`` dicts, ``Pose``, or ``pin.SE3``.
    - Fixes early-stopping, normalizes quaternions, and exposes structured ``last_result``.
    """

    def __init__(
        self,
        urdf_path: str | Path | None = None,
        jit: bool = False,
        so_path: str | Path | None = None,
        *,
        backend: str = "lm",
        use_urdf_tcp: bool = True,
        ik_config: PositionIKConfig | None = None,
    ) -> None:
        self.robot_config = leju_dual_arm_config(
            urdf_path=urdf_path,
            use_urdf_tcp=use_urdf_tcp,
        )
        self.urdf_path = str(self.robot_config.urdf_path)
        self.useJit = jit

        if ik_config is None:
            use_so = so_path is not None and str(so_path) != "None"
            eff_backend = "casadi" if use_so else backend
            cache_dir = Path(so_path).parent if use_so and Path(str(so_path)).suffix == ".so" else None
            ik_config = PositionIKConfig(
                backend=eff_backend,
                use_so=use_so,
                cache_dir=cache_dir,
                jit=jit,
            )

        self.solver = GeneralPositionIK(self.robot_config, ik_config)
        self.kinematics = self.solver.kinematics
        self.joint_indices = dict(self.kinematics.joint_q_indices)
        self.init_data = self.kinematics.nominal_q.copy()
        self.init_time = self.solver.init_time_s
        self.total_ik_time = 0.0
        self.last_result: IKResult | None = None

    @staticmethod
    def quat_to_rot_np(q: Any) -> np.ndarray:
        """Convert [qx, qy, qz, qw] quaternion (normalized) to 3x3 rotation matrix."""
        return quat_to_rot_matrix(q)

    def get_arm_q(self, q: Any, side: str = "r") -> np.ndarray:
        ee = "left" if side in ("l", "left") else "right"
        return self.solver.get_ee_q(q, ee)

    def forward_kinematics(self, q: Any) -> dict[str, Pose]:
        return self.solver.forward_kinematics(q)

    def export_so(
        self,
        output_so: str | Path | None = None,
        condaPath: str | Path | None = None,
    ) -> dict[tuple[str, ...], Path]:
        out_dir = None if output_so is None else (
            Path(output_so).parent if Path(output_so).suffix == ".so" else Path(output_so)
        )
        return self.solver.export_so(output_dir=out_dir, conda_prefix=condaPath)

    def solve_ik_result(
        self,
        left_wrist: Any,
        right_wrist: Any,
        q_init: Any = None,
        max_iters: int = 120,
        pos_threshold: float = 1e-4,
        ori_threshold: float = 1e-4,
        max_step_rad: float | None = None,
    ) -> IKResult:
        """Solve dual-arm IK and return the full structured :class:`IKResult`."""
        result = self.solver.solve(
            {"left": Pose.from_any(left_wrist), "right": Pose.from_any(right_wrist)},
            q_init=q_init,
            max_iterations=max_iters,
            pos_tolerance=pos_threshold,
            ori_tolerance=ori_threshold,
            max_step_rad=max_step_rad,
        )
        self.last_result = result
        self.total_ik_time = result.solve_time_s
        self.init_data = result.q.copy()
        return result

    def solve_ik(
        self,
        left_wrist: Any,
        right_wrist: Any,
        q_init: Any = None,
        max_iters: int = 120,
        pos_threshold: float = 1e-4,
        ori_threshold: float = 1e-4,
        max_step_rad: float | None = None,
    ) -> np.ndarray:
        """Solve dual-arm IK and return the joint vector (check ``self.last_result.success``)."""
        result = self.solve_ik_result(
            left_wrist,
            right_wrist,
            q_init=q_init,
            max_iters=max_iters,
            pos_threshold=pos_threshold,
            ori_threshold=ori_threshold,
            max_step_rad=max_step_rad,
        )
        return result.q.copy()


def main(use_so: bool = False, backend: str = "lm", urdf_path: str | None = None) -> None:
    solver = LJArmIK(
        urdf_path=urdf_path,
        backend="casadi" if use_so else backend,
        so_path="auto" if use_so else None,
    )
    left_target = euler_to_homomat(0, -90, 0, x=0.30, y=0.25, z=0.20)
    right_target = euler_to_homomat(0, -90, 0, x=0.30, y=-0.25, z=0.20)

    result = solver.solve_ik_result(left_target, right_target)
    left_arm = solver.get_arm_q(result.q, side="l")
    right_arm = solver.get_arm_q(result.q, side="r")
    print(f"success={result.success} | {result.message}")
    print(f"pos_err={result.position_errors} | ori_err={result.orientation_errors}")
    print(f"left_arm (rad):  {np.round(left_arm, 4)}")
    print(f"right_arm (rad): {np.round(right_arm, 4)}")
    print(f"[初始化耗时] {solver.init_time * 1000:.2f} ms")
    print(f"[IK总求解耗时] {solver.total_ik_time * 1000:.2f} ms")


__all__ = [
    "IKResult",
    "KuavoROSController",
    "LJArmIK",
    "Pose",
    "UseIKMoveArm",
    "euler_to_homomat",
    "euler_to_quaternion",
    "quat_to_rot_matrix",
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leju dual-arm position IK demo")
    parser.add_argument("--use_so", type=int, default=0, choices=[0, 1])
    parser.add_argument("--backend", type=str, default="lm", choices=["lm", "casadi"])
    parser.add_argument("--urdf", type=str, default=None)
    args = parser.parse_args()
    main(use_so=bool(args.use_so), backend=args.backend, urdf_path=args.urdf)
