"""CLI for generating ArUco markers and verifying frozen calibration profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import RobotConfig
from ..kinematics import RobotKinematics
from .aruco import generate_marker_sheet
from .profile import CalibrationProfile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ik.calibration", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-markers", help="Generate printable PNG ArUco/AprilTag markers")
    gen.add_argument("--ids", type=int, nargs="+", required=True, help="Marker IDs to export")
    gen.add_argument("--out", type=Path, required=True, help="Output directory")
    gen.add_argument("--dict", dest="dictionary", default="DICT_4X4_50", help="OpenCV ArUco dictionary name")
    gen.add_argument("--size-px", type=int, default=400, help="Marker image width in pixels")

    ver = sub.add_parser("verify", help="Verify a frozen CalibrationProfile JSON against a RobotConfig")
    ver.add_argument("--profile", type=Path, required=True, help="CalibrationProfile JSON path")
    ver.add_argument("--robot-config", type=Path, default=None, help="Optional RobotConfig JSON for fingerprint check")
    ver.add_argument("--robot-name", default=None, help="Optional expected robot_name")

    args = parser.parse_args(argv)
    if args.command == "generate-markers":
        paths = generate_marker_sheet(
            args.ids, args.out, dictionary_name=args.dictionary, marker_px=args.size_px
        )
        print(json.dumps({"generated": [str(p) for p in paths]}, indent=2))
        return 0

    kin = RobotKinematics(RobotConfig.from_json(args.robot_config)) if args.robot_config else None
    profile = CalibrationProfile.load(args.profile, robot_name=args.robot_name, kinematics=kin)
    summary = {
        "ok": True,
        "robot_name": profile.robot_name,
        "config_fingerprint": profile.config_fingerprint,
        "arms": {
            name: {
                "max_joint_offset_deg": float(
                    abs(arm.joint_offsets).max() * 180.0 / 3.141592653589793
                ),
                "tool_translation_mm": [round(float(v) * 1000.0, 3) for v in arm.tool_translation],
                "tool_rotation_deg": round(
                    float((arm.tool_rotvec @ arm.tool_rotvec) ** 0.5) * 180.0 / 3.141592653589793, 4
                ),
            }
            for name, arm in profile.arms.items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
