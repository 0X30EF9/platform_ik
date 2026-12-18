"""Out-of-sample bimanual shoulder approaches, simulated only."""
import json
from pathlib import Path

import numpy as np

from .collision import CollisionChecker
from .sim import DEMO
from .tracking import BODY, DURATION, run

SEED = 739111
COUNT = 18


def paths():
    """Vary both arms and wrist orientations, with no post-selection by success."""
    rng = np.random.default_rng(SEED)
    for _ in range(COUNT):
        initial = DEMO.copy()
        initial[7:] = rng.uniform([-.6, -.03, -.45, -2., -.55, -.28, -.5],
                                  [.6, -.005, .45, -.85, .55, .28, .5])
        motion = rng.uniform(-.085, .085, 14)
        motion[8] = rng.uniform(.08, .125) - initial[8]

        def trajectory(t, q=initial, delta=motion):
            return q + delta * (.5 - .5 * np.cos(2 * np.pi * t / DURATION))

        yield trajectory


def score(checker, path, active):
    try:
        result = run(initial=path(0.), trajectory=path, checker=checker, active=active)
    except RuntimeError:
        return {"aborted": True}
    return {
        "aborted": False,
        "frames": result["frames"],
        "holds": result["pair_holds"],
        "limited": result["limited_frames"],
        "adjusted": result.get("active", {}).get("adjusted_frames", 0),
        "physics_segments": result["guard"]["physics_segments"],
        "min_torso_mm": result["guard"]["sampled_arm_torso_min_mm"],
        "min_cross_mm": result["guard"]["sampled_arm_arm_min_mm"],
        "min_joint_margin_rad": result["min_measured_margin_rad"],
        "max_command_step_rad": result["command_step_rad"]["max"],
        "max_command_acceleration_rad_s2": result["command_accel_rad_s2"]["max"],
        "ik_max_mm": result["ik_mm"]["max"],
        "p95_mm": result["substep_tracking_mm"]["p95"],
        "peak_mm": result["substep_tracking_mm"]["max"],
        "p95_mrad": result["substep_tracking_mrad"]["p95"],
    }


def benchmark():
    checker = CollisionChecker()
    records = []
    for i, path in enumerate(paths()):
        closest = checker.check(path(DURATION / 2), BODY).arm_torso
        records.append({
            "case": i, "midpoint_mm": 1000 * closest.distance_m,
            "midpoint_parts": closest.geometries,
            "passive": score(checker, path, False), "active": score(checker, path, True)})
    return {
        "seed": SEED, "urdf_sha256": checker.urdf_sha256,
        "scope": "18 synthetic 6 s out-and-back paths. Both TCPs move. Default tracking "
                 "plant and torso, 50 Hz and 2 ms substeps, same 20 mm capsule guard. "
                 "Start at rest at each initial pose. P95 uses all substeps of each run, "
                 "including holds. No contact or measured hardware geometry.",
        "cases": records,
    }


if __name__ == "__main__":
    report = benchmark()
    Path("evidence/active_challenge.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
