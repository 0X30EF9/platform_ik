"""Backward-compatible quaternion-target entry point for Leju dual-arm position IK.

Consolidated with :mod:`ik.leju_lb_ik` so matrix, Pose, and ``{'pos', 'quat'}``
targets share a single unified implementation without duplicated solver code.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ik.adapters.kuavo_ros import KuavoROSController, UseIKMoveArm
from ik.leju_lb_ik import LJArmIK
from ik.types import (
    IKResult,
    Pose,
    euler_to_homomat,
    euler_to_quaternion,
    quat_to_rot_matrix,
)


def main(use_so: bool = False, backend: str = "lm", urdf_path: str | None = None) -> None:
    solver = LJArmIK(
        urdf_path=urdf_path,
        backend="casadi" if use_so else backend,
        so_path="auto" if use_so else None,
    )
    left_quat = euler_to_quaternion(0, -90, 0, degrees=True)
    right_quat = euler_to_quaternion(0, -90, 0, degrees=True)

    left_target = {"pos": np.array([0.35, 0.25, 0.25]), "quat": left_quat}
    right_target = {"pos": np.array([0.35, -0.25, 0.20]), "quat": right_quat}

    result = solver.solve_ik_result(left_target, right_target)
    fk = solver.forward_kinematics(result.q)
    print(f"success={result.success} | {result.message}")
    print(f"left  target={left_target['pos']} actual={np.round(fk['left'].position, 5)}")
    print(f"right target={right_target['pos']} actual={np.round(fk['right'].position, 5)}")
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
    parser = argparse.ArgumentParser(description="Leju dual-arm quaternion position IK demo")
    parser.add_argument("--use_so", type=int, default=0, choices=[0, 1])
    parser.add_argument("--backend", type=str, default="lm", choices=["lm", "casadi"])
    parser.add_argument("--urdf", type=str, default=None)
    args = parser.parse_args()
    main(use_so=bool(args.use_so), backend=args.backend, urdf_path=args.urdf)
