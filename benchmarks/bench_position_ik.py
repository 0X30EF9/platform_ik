"""Offline LM comparison on the synthetic arm or an external URDF and NPZ.

NPZ arrays: names (J,) lists joints in equal-length chain order, start_q (N,J)
uses that order, and goals (N,K,4,4) gives the K last-joint transforms in the
base frame. Only the starting positions and goal poses are used for solving.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ik import EndEffectorConfig, GeneralPositionIK, Pose, PositionIKConfig, RobotConfig, RobotKinematics

Case = tuple[np.ndarray, dict[str, Pose]]


def fixture_cases(count: int) -> tuple[RobotKinematics, list[Case]]:
    kin = RobotKinematics(RobotConfig.from_json(ROOT / "tests/fixtures/redundant_arm.json"))
    rng = np.random.default_rng(2026)
    low, high = kin.lower_limits, kin.upper_limits
    starts = rng.uniform(0.6 * low, 0.6 * high, (count, kin.nq))
    starts[::2] *= 0.08  # Include nearly extended postures.
    goals = np.clip(starts + rng.uniform(-0.2, 0.2, starts.shape), low, high)
    return kin, [(q, kin.forward_kinematics(goal)) for q, goal in zip(starts, goals)]


def archive_cases(
    urdf: Path, archive: Path, base_frame: str, count: int | None,
) -> tuple[RobotKinematics, list[Case]]:
    with np.load(archive, allow_pickle=False) as data:
        names = data["names"].astype(str).tolist()
        starts, goals = data["start_q"], data["goals"]
    if (
        goals.ndim != 4 or goals.shape[2:] != (4, 4) or not goals.shape[1]
        or not len(goals) or starts.shape != (len(goals), len(names))
        or not names or len(set(names)) != len(names) or len(names) % goals.shape[1]
    ):
        raise ValueError("Expected names (J,), start_q (N,J), goals (N,K,4,4) with K equal-length chains")
    width = len(names) // goals.shape[1]
    chains = [tuple(names[i:i + width]) for i in range(0, len(names), width)]
    ees = tuple(EndEffectorConfig(c[-1], c[-1], active_joints=c) for c in chains)
    kin = RobotKinematics(RobotConfig(urdf, ees, base_frame=base_frame))
    columns = [names.index(name) for name in kin.active_joint_names]
    cases = [
        (q[columns], {ee.name: Pose.from_matrix(pose) for ee, pose in zip(ees, poses)})
        for q, poses in zip(starts[:count], goals[:count])
    ]
    return kin, cases


def benchmark(label: str, kin: RobotKinematics, cases: list[Case], cfg: PositionIKConfig) -> None:
    solver = GeneralPositionIK(kin.config, cfg, kinematics=kin)
    times = np.empty(len(cases))
    passed = violations = 0
    max_pos = max_ori = max_jump = 0.0
    for i, (q, targets) in enumerate(cases):
        start = perf_counter()
        result = solver.solve(targets, q_init=q)
        times[i] = (perf_counter() - start) * 1000

        # Recheck the returned configuration outside the timed solve, including failures.
        actual = kin.forward_kinematics(result.q)
        pos = max(np.linalg.norm(actual[k].position - p.position) for k, p in targets.items())
        ori = max(np.linalg.norm(pin.log3(actual[k].rotation @ p.rotation.T)) for k, p in targets.items())
        jump = float(np.max(np.abs(result.q - q)))
        max_pos, max_ori, max_jump = max(pos, max_pos), max(ori, max_ori), max(jump, max_jump)
        inside = cfg.max_step_rad is None or jump <= cfg.max_step_rad
        violations += int(not inside)
        passed += int(
            result.success and inside
            and (not cfg.pos_weight or pos < cfg.pos_tolerance)
            and (not cfg.ori_weight or ori < cfg.ori_tolerance)
        )

    p50, p95 = np.percentile(times, [50, 95])
    strict = "disabled" if cfg.max_step_rad is None else f"{violations} violations"
    print(f"{label}  damping={cfg.damping_mode}  trust={cfg.trust_region_step}  "
          f"proximal={cfg.proximal_fallback}  max_restarts={cfg.max_restarts}")
    print(f"  pass {passed}/{len(cases)} ({passed / len(cases):.2%})  failures={len(cases) - passed}")
    print(f"  latency (ms)  mean={times.mean():.3f}  P50={p50:.3f}  P95={p95:.3f}  max={times.max():.3f}")
    print(f"  max errors  pos={max_pos:.6g} m  ori={max_ori:.6g} rad  jump={max_jump:.10g} rad")
    print(f"  strict jump <= max_step_rad  {strict}")


def optional_float(value: str) -> float | None:
    return None if value.lower() == "none" else float(value)


def trust_region_step(value: str) -> float | str | None:
    return value if value == "auto" else optional_float(value)


def main() -> None:
    defaults = PositionIKConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--cases-npz", type=Path)
    parser.add_argument("--base-frame", default="universe", help="external archive reference frame")
    parser.add_argument("--count", type=int, help="default 64 fixture cases or the entire NPZ")
    parser.add_argument("--damping-mode", choices=("fixed", "relative", "marquardt"),
                        help="run only the selected mode (default compares legacy and new settings)")
    parser.add_argument("--trust-region-step", type=trust_region_step, default=defaults.trust_region_step,
                        help="auto, float or none")
    parser.add_argument("--proximal-fallback", action=argparse.BooleanOptionalAction,
                        default=defaults.proximal_fallback)
    parser.add_argument("--wrap-full-turn-joints", action=argparse.BooleanOptionalAction,
                        default=False, help="treat full-turn revolute joints as seamless")
    parser.add_argument("--max-step-rad", type=optional_float, default=0.25, help="float or none")
    parser.add_argument("--max-restarts", type=int, help="override the restart budget for both profiles")
    parser.add_argument("--pos-weight", type=float, default=defaults.pos_weight)
    parser.add_argument("--ori-weight", type=float, default=defaults.ori_weight)
    args = parser.parse_args()
    if (args.urdf is None) != (args.cases_npz is None):
        parser.error("supply --urdf and --cases-npz together")
    if args.count is not None and args.count <= 0:
        parser.error("--count must be positive")

    cfg = PositionIKConfig(
        damping_mode=args.damping_mode or defaults.damping_mode, trust_region_step=args.trust_region_step,
        proximal_fallback=args.proximal_fallback, max_step_rad=args.max_step_rad,
        wrap_full_turn_joints=args.wrap_full_turn_joints,
        max_restarts=defaults.max_restarts if args.max_restarts is None else args.max_restarts,
        pos_weight=args.pos_weight, ori_weight=args.ori_weight,
    )
    if args.urdf:
        kin, cases = archive_cases(args.urdf, args.cases_npz, args.base_frame, args.count)
    else:
        kin, cases = fixture_cases(args.count or 64)
    frames = ", ".join(ee.frame_name for ee in kin.config.end_effectors)
    print(f"{kin.config.urdf_path.name}  sha256={kin.urdf_sha256[:12]}  {kin.config.base_frame} -> {frames}")
    print(f"max_step_rad={cfg.max_step_rad}  pos_weight={cfg.pos_weight:g}  ori_weight={cfg.ori_weight:g}  "
          f"wrap_full_turn_joints={cfg.wrap_full_turn_joints}")
    if args.damping_mode is None:
        # The legacy solver disabled restarts for capped solves.
        legacy = replace(cfg, damping_mode="fixed", trust_region_step=None, proximal_fallback=False)
        if cfg.max_step_rad is not None and args.max_restarts is None:
            legacy = replace(legacy, max_restarts=0)
        benchmark("legacy", kin, cases, legacy)
    benchmark("selected" if args.damping_mode else "new", kin, cases, cfg)


if __name__ == "__main__":
    main()
