"""CLI utility to compile config-hashed CasADi shared-library (.so) position IK solvers."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ik.config import PositionIKConfig, RobotConfig, leju_dual_arm_config
from ik.position_ik import GeneralPositionIK


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CasADi position IK shared libraries (.so)")
    parser.add_argument("--config", type=Path, default=None, help="Path to a RobotConfig JSON file")
    parser.add_argument("--urdf", type=Path, default=None, help="URDF path (when --config is omitted)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for .so files")
    parser.add_argument(
        "--conda-prefix",
        type=Path,
        default=None,
        help="Optional conda environment prefix (defaults to $CONDA_PREFIX)",
    )
    args = parser.parse_args()

    robot_cfg = (
        RobotConfig.from_json(args.config)
        if args.config is not None
        else leju_dual_arm_config(urdf_path=args.urdf)
    )
    ik_cfg = PositionIKConfig(backend="casadi", jit=False, cache_dir=args.output_dir)
    solver = GeneralPositionIK(robot_cfg, ik_cfg)
    exported = solver.export_so(output_dir=args.output_dir, conda_prefix=args.conda_prefix)
    for group, path in exported.items():
        print(f"Exported group {group} -> {path}")


if __name__ == "__main__":
    main()
