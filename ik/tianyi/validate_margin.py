"""Out-of-sample paired IK checks and warm-started paths near both joint stops."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import refine as ik
from .tianxing_ik import TianxingArmIK

# One distant failure here motivated extra recovery. Keep these regression
# inputs and use a separate fresh split to check the final solver.
SEEDS = (3141592, 235711, 8675309)
FRESH = (104729, 15485863, 32452843)
MARGIN = .05
METHODS = {"before_margin": ik.solve_pose, "refined": ik.solve}
TORSO = np.array([.10, .15, -.18, .16])
POSTURES = {"left": [-.46, .63, .24, -1.2, .40, .18, -.21],
            "right": [-.53, -.74, -.27, -1.3, -.35, .19, .29]}


def _measure(arm, q, seed, torso, target):
    if q is None or not ik._in_limits(q, arm.lower, arm.upper):
        return None
    dp, dr = ik._error(ik._fk(arm, q, torso)[0], target)
    if dp > ik.POS_TOL or dr > ik.ROT_TOL:
        return None
    return np.array([arm._limit_margin(q), max(abs(q - seed)), 1000 * dp, dr])


def _report(values):
    if not values:
        return {"accepted": 0}
    margin, step, mm, angle = np.array(values).T
    return {
        "accepted": len(margin),
        "margin_below_0.05_rad": int(sum(margin < MARGIN)),
        "margin_min_rad": float(min(margin)),
        "margin_p05_rad": float(np.percentile(margin, 5)),
        "margin_median_rad": float(np.median(margin)),
        "step_rad": ik._stats(step),
        "jumps_over_0.15_rad": int(sum(step > ik.SMALL_JOINT + 1e-12)),
        "position_mm": ik._stats(mm),
        "rotation_rad": ik._stats(angle),
    }


def paired(seeds=SEEDS):
    rows = {m: [] for m in METHODS}
    micro = {m: [] for m in METHODS}
    failures = {m: [] for m in METHODS}
    improvements, regressions = 0, []
    for rng_seed in seeds:
        rng = np.random.default_rng(rng_seed)
        for side in POSTURES:
            arm = TianxingArmIK(side, ik.URDF)
            for kind, index, seed, body, target in ik._samples(arm, rng):
                case = f"{rng_seed}/{side}/{kind}/{index}"
                dp, dr = ik._error(ik._fk(arm, seed, body)[0], target)
                small = dp <= ik.SMALL_POS and dr <= ik.SMALL_ROT
                result = {}
                for name, solve in METHODS.items():
                    q = solve(arm, seed, body, target)
                    row = _measure(arm, q, seed, body, target)
                    if row is None:
                        failures[name].append(case)
                        continue
                    result[name] = row
                    rows[name].append(row)
                    if small:
                        micro[name].append(row)
                if "before_margin" not in result:
                    continue
                if "refined" not in result:
                    regressions.append(case)
                    continue
                old, new = result["before_margin"], result["refined"]
                improvements += int(new[0] > old[0] + 1e-8)
                # Numerical floors of 1 nm, 1 nrad. Only small moves below
                # 5 mrad may grow and then by at most 40 percent.
                bound = max(old[1], min(ik.RECOVERY_STEP, 1.4 * old[1]))
                if (new[0] < old[0] - 1e-10 or (small and new[1] > bound + 1e-10)
                        or new[2] > max(1e-6, old[2]) + 1e-10
                        or new[3] > max(1e-9, old[3]) + 1e-12):
                    regressions.append(case)
    return {"rng_seeds": list(seeds), "n": len(seeds)*2*ik.N_PER_GROUP*len(ik.CASES),
            "all": {k: _report(v) for k, v in rows.items()},
            "small": {k: _report(v) for k, v in micro.items()},
            "failures": failures, "improved_margin_count": improvements,
            "lost_success_margin_precision_or_small_step": regressions}


def paths(randomised=False):
    """One outward and return cycle per joint and bound, sampled at 50 Hz."""
    rng = np.random.default_rng(73913)
    for side, posture in POSTURES.items():
        arm = TianxingArmIK(side, ik.URDF)
        for j in range(7):
            for edge in (-1, 1):
                start = np.array(posture)
                start[j] = arm.lower[j] + .014 if edge < 0 else arm.upper[j] - .014
                delta = np.array([.09, .06, -.06, .09, .08, .1, -.12])
                delta[j] = -.009 * edge
                if randomised:
                    start += rng.uniform(-.1, .1, 7)
                    start[j] = (arm.lower[j] if edge < 0 else arm.upper[j]) - edge * .014
                    delta = rng.uniform(-.12, .12, 7)
                    delta[j] = -.009 * edge
                phase = np.linspace(0, 2*np.pi, 81)[1:]
                goals = start + np.outer(.5 - .5 * np.cos(phase), delta)
                if not np.all((arm.lower <= goals) & (goals <= arm.upper)):
                    raise ValueError("Bad synthetic joint path")
                targets = [arm.forward(q, dict(zip(ik.TORSO, TORSO))) for q in goals]
                suffix = "lower" if edge < 0 else "upper"
                yield arm, f"{side}/{j+1}/{suffix}", start, targets


def sweep(randomised=False):
    out = {}
    for name, solve in METHODS.items():
        points, changes, failed, below = [], [], [], {}
        for arm, path, start, targets in paths(randomised):
            command, last_step = start.copy(), np.zeros(7)
            below[path] = 0
            for i, target in enumerate(targets):
                q = solve(arm, command, TORSO, target)
                row = _measure(arm, q, command, TORSO, target)
                if row is None:
                    failed.append(f"{path}/{i}")
                    q = command
                else:
                    points.append(row)
                    below[path] += int(row[0] < MARGIN)
                step = q - command
                changes.append(float(np.max(abs(step - last_step))))
                last_step, command = step, q
        out[name] = {**_report(points), "holds": failed, "low_margin_by_path": below,
                     "max_axis_second_difference_rad": ik._stats(changes)}
    return out


def benchmark():
    return {
        "scope": "Kinematic FK of accepted solutions only. No dynamics, payload or contact.",
        "acceptance": "URDF bounds, 1 mm and 5 mrad. Smaller is better except margin and accepted count.",
        "paired": paired(),
        "fresh": paired(FRESH),
        "sweep_setup": "28 warm-start paths x 80 steps, both arms, each lower/upper limit. "
                       "First posture 0.014 rad from stop. Hold on failure. 20 ms sample period. "
                       "Each algorithm feeds its own accepted solution into the next frame.",
        "sweep": sweep(),
        "randomised_setup": "Separate 28 paths with perturbed starting postures and random excursions, "
                            "seed 73913. Same distance to initial limit, duration and sampling.",
        "randomised_sweep": sweep(True),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evidence/limits.json"))
    args = parser.parse_args()
    report = benchmark()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(args.output)
    if any(report[key]["lost_success_margin_precision_or_small_step"] for key in ("paired", "fresh")):
        raise SystemExit("Margin regression on a paired input")
