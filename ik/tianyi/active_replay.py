"""Causal single-arm command replay for TY2 active avoidance. Offline only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import refine as ik
from .collision import CollisionChecker
from .command_replay import _ArmTorso, _GAP_NS, _IDS, _ZERO, _records
from .tianxing_ik import TianxingArmIK

_METHODS = ("refined", "active")
_WARNING_MM = 20.


def _pose(arm, geometry, seed, q, target):
    """Score the net joint change and independent URDF FK, including zero-step holds."""
    dp, dr = ik._error(ik._fk(arm, q, _ZERO)[0], target)
    return dict(position_mm=1000 * dp, rotation_rad=dr, step_rad=float(np.max(np.abs(q - seed))),
                fk_ok=dp <= ik.POS_TOL and dr <= ik.ROT_TOL, **geometry.measure(q))


def _step(arm, geometry, solver, seed, target):
    active = solver is not None
    warned = geometry.measure(seed)["clearance"] <= _WARNING_MM
    if active:
        reply = solver.solve_arm(arm.side, seed.copy(), _ZERO.copy(), target.copy())
        q, reason, adjusted = reply.q, reply.reason, reply.adjusted
    else:
        q = ik.solve(arm, seed.copy(), _ZERO.copy(), target.copy())
        reason, adjusted = "no_solution" if q is None else "solved", False
    row = dict(reason=reason, adjusted=bool(adjusted), no_solution=q is None,
               seed_warning=warned, candidate_warning=False)
    # Call the active solver even for warned reset seeds to verify its refusal.
    # These are unstartable requests, never treated as acceptable holds.
    if active and warned:
        return seed, dict(row, outcome="blocked_seed")
    if q is None:
        outcome = "no_solution"
    elif q.shape != (7,) or not np.isfinite(q).all() or not ik._in_limits(q, arm.lower, arm.upper):
        outcome = "invalid_joints"
    else:
        trial = _pose(arm, geometry, seed, q, target)
        row["candidate_warning"] = trial["clearance"] <= _WARNING_MM
        if not trial["fk_ok"]:
            outcome = "fk_rejected"
        elif active and row["candidate_warning"]:
            outcome = "warning_rejected"
        else:
            return q.copy(), dict(row, outcome="accepted", pose=trial)
    return seed, dict(row, outcome=outcome, pose=_pose(arm, geometry, seed, seed, target))


def _metrics(poses):
    return {
        "frames": len(poses),
        "outside_fk_tolerance": sum(not p["fk_ok"] for p in poses),
        **{k: ik._stats([p[k] for p in poses]) for k in ("position_mm", "rotation_rad", "step_rad")},
        "steps_over_0.15_rad": sum(p["step_rad"] > ik.SMALL_JOINT + 1e-12 for p in poses),
        "min_margin_rad": min((p["margin"] for p in poses), default=None),
        "margin_below_0.05_rad": sum(p["margin"] < .05 for p in poses),
        "min_clearance_mm": min((p["clearance"] for p in poses), default=None),
        "warnings": sum(p["clearance"] <= _WARNING_MM for p in poses),
        "overlaps": sum(p["clearance"] <= 0 for p in poses),
    }


def _summary(rows, continuous):
    blocked = [r for r in rows if r["outcome"] == "blocked_seed"]
    accepted = [r for r in rows if r["outcome"] == "accepted"]
    holds = [r for r in rows if "pose" in r and r["outcome"] != "accepted"]
    stats = {
        "requests": len(rows), "accepted": len(accepted), "holds": len(holds),
        "blocked_seed": len(blocked),
        "returned_despite_blocked_seed": sum(not r["no_solution"] for r in blocked),
        "no_solution_including_blocked": sum(r["no_solution"] for r in rows),
        "adjusted_accepted": sum(r["adjusted"] for r in accepted),
        "candidate_warnings": sum(r["candidate_warning"] for r in rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "solver_reasons": dict(Counter(r["reason"] for r in rows)),
        "accepted_only": _metrics([r["pose"] for r in accepted]),
        "including_holds": _metrics([r["pose"] for r in rows if "pose" in r]),
    }
    if holds:
        stats["holds_only"] = _metrics([r["pose"] for r in holds])
    if continuous:
        longest = streak = 0
        last = {}
        for r in rows:
            if r["segment"] not in last or r["outcome"] == "accepted":
                streak = 0
            streak += int(r["outcome"] != "accepted")
            longest = max(longest, streak)
            last[r["segment"]] = r["pose"]
        stats.update(
            step_change_rad=ik._stats([r["step_change"] for r in rows if "step_change" in r]),
            longest_hold_frames=longest,
            segments_with_holds=len({r["segment"] for r in holds}),
            segments_with_warnings=len({r["segment"] for r in rows
                                        if r["pose"]["clearance"] <= _WARNING_MM}),
            last_step_per_nonempty_segment=_metrics(list(last.values())),
        )
    return stats


def _comparison(pairs, *, continuous=False):
    comparison = {"pairs": len(pairs)}
    for name in _METHODS:
        comparison[name] = _summary([p[name] for p in pairs], continuous)
    if not continuous:
        # Only the reset experiment has identical seeds. Match the solver's
        # numerical floors of 1 nm, 1 nrad and its per-axis correction budget.
        common = [(p["refined"]["pose"], p["active"]["pose"]) for p in pairs
                  if all(p[k]["outcome"] == "accepted" for k in _METHODS)]
        comparison["paired"] = {
            "accepted_both": len(common),
            "warnings_resolved": sum(a["clearance"] <= _WARNING_MM < b["clearance"]
                                     for a, b in common),
            "position_regressions": sum(b["position_mm"] > max(a["position_mm"], 1e-6) + 1e-10
                                        for a, b in common),
            "rotation_regressions": sum(b["rotation_rad"] > max(a["rotation_rad"], 1e-9) + 1e-12
                                        for a, b in common),
            "margin_regressions": sum(b["margin"] < a["margin"] - 1e-12 for a, b in common),
            "over_step_budget": sum(b["step_rad"] > max(a["step_rad"], .020) + 1e-12
                                    for a, b in common),
        }
    return comparison


def benchmark(path, *, solver_factory=None):
    if solver_factory is None:
        from .avoidance import ActiveIK
        solver_factory = ActiveIK
    content = Path(path).read_bytes()
    arms = {side: TianxingArmIK(side, ik.URDF) for side in _IDS}
    geometry = {side: _ArmTorso(arm) for side, arm in arms.items()}
    reset_solver = solver_factory()
    previous = None
    frames, starts, skipped = Counter(), Counter(), Counter()
    reset, rolling = [], []
    for stamp, side, recorded in _records(content):
        arm, geom = arms[side], geometry[side]
        if not ik._in_limits(recorded, arm.lower, arm.upper):
            raise ValueError("Command outside URDF limits, refusing to clip a recorded pose")
        frames[side] += 1
        if previous is None or side != previous[1] or not 0 < stamp - previous[0] <= _GAP_NS:
            blocked = geom.measure(recorded)["clearance"] <= _WARNING_MM
            starts[side] += 1
            segment = sum(starts.values())
            skipped[side] += int(blocked)
            if not blocked:
                rolling_solver = solver_factory()
                seeds = {name: recorded.copy() for name in _METHODS}
                previous_step = {}
        else:
            target = arm.forward(recorded, dict(zip(ik.TORSO, _ZERO)))
            fixed = {}
            for name, solver in zip(_METHODS, (None, reset_solver)):
                _, fixed[name] = _step(arm, geom, solver, previous[2], target)
            reset.append(fixed)
            if not blocked:
                chained = {}
                for name, solver in zip(_METHODS, (None, rolling_solver)):
                    seed = seeds[name]
                    seeds[name], row = _step(arm, geom, solver, seed, target)
                    step = seeds[name] - seed
                    if name in previous_step:
                        row["step_change"] = float(np.max(np.abs(step - previous_step[name])))
                    previous_step[name] = step
                    chained[name] = dict(row, segment=segment)
                rolling.append(chained)
        previous = stamp, side, recorded
    if previous is None:
        raise ValueError("Empty command log")
    warned = [r for r in reset if r["refined"]["seed_warning"]]
    clear = [r for r in reset if not r["refined"]["seed_warning"]]
    entries = [r for r in clear if r["refined"]["candidate_warning"]]
    return {
        "scope": "Offline TY2 /arm/cmd_pos replay. No synchronized feedback, dynamics or hardware. "
                 "One arm against upper torso only, uncalibrated capsule endpoints. "
                 "No opposite arm. ActiveIK reviews the arm-to-torso segment before acceptance. "
                 "Step change is the largest axis second difference within each segment, "
                 "not a time-normalized acceleration.",
        "input_sha256": sha256(content).hexdigest(),
        "urdf_sha256": sha256(ik.URDF.read_bytes()).hexdigest(),
        "geometry": CollisionChecker.version,
        "frames_by_side": dict(frames),
        "scoring": "Goal from recorded TCP FK in base_footprint at zero model torso. Independent "
                   "URDF FK, 1 mm and 0.005 rad, joint limits. Steps are maximum absolute axis "
                   "changes from each method's actual seed. Refined IK may accept warnings. "
                   "Active rejects endpoints at or below 20 mm. Failed requests hold the seed "
                   "and are scored against the current goal. Blocked seeds have no output.",
        "reset": {
            "policy": "Both solvers start from the preceding recorded command on each pair. "
                      "New warnings are refined candidates at or below 20 mm from a clear seed. "
                      "Among jointly accepted results compare FK above 1 nm and 1 nrad floors, "
                      "minimum limit margin, and a step budget of max(refined step, 0.020 rad).",
            "pairs": len(reset),
            "warned_seed": _comparison(warned),
            "clear_seed": _comparison(clear),
            "new_warning_subset": _comparison(entries),
        },
        "continuous": {
            "policy": "Start at each segment's first recorded pose. Split at side changes, "
                      "nonpositive dt or gaps over 100 ms. Skip an entire segment for both methods "
                      "if its first pose triggers a warning. Each method feeds back only its own "
                      "last accepted result, never the next recorded seed.",
            "segments_by_side": dict(starts),
            "blocked_segments_by_side": dict(skipped),
            "segments": sum(starts.values()),
            "blocked_segments": sum(skipped.values()),
            "skipped_pairs": len(reset) - len(rolling),
            **_comparison(rolling, continuous=True),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Local single-arm command JSON lines")
    parser.add_argument("--output", type=Path, default=Path("evidence/active_replay.json"))
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate summary destination")
    result = benchmark(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
