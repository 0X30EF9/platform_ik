"""Offline single-arm IK checks on recorded /arm/cmd_pos commands, without feedback."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pinocchio as pin

from . import refine as ik
from .collision import CollisionChecker, _Group, _TORSO, _arm
from .tianxing_ik import VERSION, TianxingArmIK

_IDS = {"left": tuple(range(11, 18)), "right": tuple(range(21, 28))}
_GAP_NS = 100_000_000
_ZERO = np.zeros(4)


def _records(content):
    """Preserve file order, reject malformed rows without echoing private input."""
    for i, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
        try:
            row = json.loads(line)
            sec, ns = row["stamp"]["sec"], row["stamp"]["nanosec"]
            if type(sec) is not int or type(ns) is not int or sec < 0 or not 0 <= ns < 10**9:
                raise ValueError
            positions = row["positions"]
            if not isinstance(positions, list) or len(positions) != 7:
                raise ValueError
            by_id = {}
            for name, pos in positions:
                if type(name) is not int or type(pos) not in (int, float) or not np.isfinite(float(pos)):
                    raise ValueError
                by_id[name] = pos
            side = next(s for s, ids in _IDS.items() if tuple(sorted(by_id)) == ids)
        except (KeyError, TypeError, ValueError, OverflowError, StopIteration):
            raise ValueError(f"Invalid single-arm command on line {i}") from None
        yield sec * 10**9 + ns, side, np.array([by_id[j] for j in _IDS[side]], dtype=float)


class _ArmTorso:
    """Only the specified side's nine moving capsules against four upper-torso shapes."""

    def __init__(self, arm):
        self.arm = arm
        moving = tuple(c for c in _arm(arm.side) if c.part not in ("mount", "socket"))
        self.group = _Group(arm.model, moving, _TORSO)
        self.data = arm.model.createData()
        self.config = arm.neutral.copy()
        self.config[arm.torso_indices] = _ZERO

    def measure(self, q):
        self.config[self.arm.arm_indices] = q
        pin.forwardKinematics(self.arm.model, self.data, self.config)
        nearest = self.group.nearest(self.arm.model, self.data)
        return dict(margin=self.arm._limit_margin(q), clearance=1000 * nearest.distance_m,
                    nearest=" / ".join(nearest.geometries))


def _geometry(rows):
    margins = [r["margin"] for r in rows]
    distances = [r["clearance"] for r in rows]
    return {
        "poses": len(rows),
        "min_margin_rad": min(margins, default=None),
        "margin_below_0.05_rad": sum(m < .05 for m in margins),
        "arm_torso_min_mm": min(distances, default=None),
        "arm_torso_at_or_below_20_mm": sum(d <= 20 for d in distances),
        "arm_torso_overlap": sum(d <= 0 for d in distances),
        "nearest_at_or_below_20_mm": dict(Counter(r["nearest"] for r in rows if r["clearance"] <= 20)),
    }


def _score(arm, geometry, seed, target, solve):
    q = solve(arm, seed.copy(), _ZERO.copy(), target.copy())
    if q is None or q.shape != (7,) or not np.isfinite(q).all():
        return {"outcome": "no_solution"}
    if not ik._in_limits(q, arm.lower, arm.upper):
        return {"outcome": "out_of_limits"}
    # Keep endpoint warnings independent of the FK acceptance threshold.
    pose = geometry.measure(q)
    dp, dr = ik._error(ik._fk(arm, q, _ZERO)[0], target)
    if not (dp <= ik.POS_TOL and dr <= ik.ROT_TOL):
        return dict(outcome="fk_rejected", **pose)
    return dict(outcome="accepted", position_mm=1000 * dp, rotation_rad=dr,
                step_rad=float(np.max(np.abs(q - seed))), **pose)


def _probe_entry(arm, geometry, seed, target):
    """Development probe only. Return scalar diagnostics, never a replacement command.

    Try the local redundant direction on a *new* upper-body warning. Only
    consider solutions that keep >= 0.08 rad limit margin and <= 0.02 rad
    movement, then independently verify the target and sample the joint path.
    No other arm is observable here, so the result cannot authorise a move.
    """
    q = ik.solve(arm, seed, _ZERO, target)
    if q is None or geometry.measure(seed)["clearance"] <= 20:
        return None
    full = arm.neutral.copy()
    full[arm.torso_indices] = _ZERO
    jac = arm._eval_pose_and_jac(q, full, target[:3, 3], target[:3, :3], True)[1]
    _, sigma, vt = np.linalg.svd(jac, full_matrices=True)
    if sigma[-1] <= 1e-7 * sigma[0]:
        return None
    axis = vt[-1] / np.max(np.abs(vt[-1]))
    lo = np.maximum(arm.lower + ik.MARGIN_TARGET, seed - .020)
    hi = np.minimum(arm.upper - ik.MARGIN_TARGET, seed + .020)
    if not ik._in_limits(q, lo, hi):
        return None
    best = None
    for step in (.0025, .005, .010, .015, .020):
        for sign in (-1., 1.):
            start = q + sign * step * axis
            if not ik._in_limits(start, lo, hi):
                continue
            trial = ik._refine(arm, start, _ZERO, target, lo, hi, polish=True)
            if not ik._in_limits(trial, lo, hi):
                continue
            dp, dr = ik._error(ik._fk(arm, trial, _ZERO)[0], target)
            distance = geometry.measure(trial)["clearance"]
            move = float(np.max(np.abs(trial - seed)))
            if dp > 1e-6 or dr > 5e-6 or distance <= 20.5:
                continue
            path = min(geometry.measure(v)["clearance"] for v in np.linspace(seed, trial, 129))
            if path > 20 and (best is None or move < best["step_rad"]):
                best = dict(step_rad=move, position_mm=dp * 1000, rotation_rad=dr,
                            endpoint_mm=distance, sampled_min_mm=path)
    return best


def _summary(pairs):
    result = {
        "pairs": len(pairs),
        "changed_commands": sum(r["step"] > 0 for r in pairs),
        "small_requests": sum(r["small"] for r in pairs),
        "recorded_step_rad": ik._stats([r["step"] for r in pairs]),
        "recorded_seeds": _geometry([r["seed"] for r in pairs]),
        "recorded_targets": _geometry([r["recorded"] for r in pairs]),
    }
    for method in ("original", "refined"):
        rows = [r[method] for r in pairs]
        ok = [r for r in rows if r["outcome"] == "accepted"]
        small = [r[method] for r in pairs if r["small"] and r[method]["outcome"] == "accepted"]
        assessed = [r for r in pairs if "clearance" in r[method]]
        clearance = [(r["recorded"]["clearance"], r[method]["clearance"]) for r in assessed]
        warnings = [r for r in assessed if r[method]["clearance"] <= 20]
        result[method] = {
            **{name: sum(r["outcome"] == name for r in rows)
               for name in ("accepted", "no_solution", "out_of_limits", "fk_rejected")},
            **{name: ik._stats([r[name] for r in ok])
               for name in ("position_mm", "rotation_rad", "step_rad")},
            "jumps": sum(r["step_rad"] > ik.SMALL_JOINT + 1e-12 for r in ok),
            "small_accepted": len(small),
            "small_jumps": sum(r["step_rad"] > ik.SMALL_JOINT + 1e-12 for r in small),
            "warning_seed_at_or_below_20_mm": sum(r["seed"]["clearance"] <= 20 for r in warnings),
            "warning_seed_above_20_mm": sum(r["seed"]["clearance"] > 20 for r in warnings),
            "entered_20_mm_vs_target": sum(before > 20 >= after for before, after in clearance),
            "left_20_mm_vs_target": sum(before <= 20 < after for before, after in clearance),
            **_geometry([r[method] for r in assessed]),
        }
    return result


def benchmark(path):
    content = Path(path).read_bytes()
    arms = {s: TianxingArmIK(s, ik.URDF) for s in _IDS}
    geometry = {s: _ArmTorso(arm) for s, arm in arms.items()}
    recorded = {s: [] for s in _IDS}
    outside = {s: 0 for s in _IDS}
    excluded = dict(arm_switch=0, nonpositive_dt=0, gap_over_100ms=0, out_of_limits=0)
    pairs, previous = [], None
    probes = []
    for stamp, side, q in _records(content):
        arm, geom = arms[side], geometry[side]
        valid = ik._in_limits(q, arm.lower, arm.upper)
        command_pose = geom.measure(q) if valid else None
        if valid:
            recorded[side].append(command_pose)
        else:
            outside[side] += 1
        if previous is not None:
            last, last_side, seed, seed_pose = previous
            if side != last_side:
                excluded["arm_switch"] += 1
            elif stamp <= last:
                excluded["nonpositive_dt"] += 1
            elif stamp - last > _GAP_NS:
                excluded["gap_over_100ms"] += 1
            elif seed_pose is None or not valid:
                excluded["out_of_limits"] += 1
            else:
                target = arm.forward(q, dict(zip(ik.TORSO, _ZERO)))
                dp, dr = ik._error(ik._fk(arm, seed, _ZERO)[0], target)
                pairs.append(dict(
                    side=side, step=float(np.max(np.abs(q - seed))), seed=seed_pose, recorded=command_pose,
                    small=dp <= ik.SMALL_POS and dr <= ik.SMALL_ROT,
                    original=_score(arm, geom, seed, target, ik._original),
                    refined=_score(arm, geom, seed, target, ik.solve),
                ))
                refined = pairs[-1]["refined"]
                if (refined["outcome"] == "accepted"
                        and seed_pose["clearance"] > 20 >= refined["clearance"]):
                    probes.append(_probe_entry(arm, geom, seed, target))
        # Always advance one row, including after a rejection. Never bridge over a bad command.
        previous = stamp, side, q, command_pose
    if previous is None:
        raise ValueError("Empty command log")
    found = [p for p in probes if p is not None]
    return {
        "scope": "TY2 /arm/cmd_pos single-arm command replay only. No measured pose, "
                 "synchronized feedback, execution, timing performance or tracking error.",
        "input_sha256": sha256(content).hexdigest(),
        "urdf_sha256": sha256(ik.URDF.read_bytes()).hexdigest(),
        "original_version": VERSION,
        "inputs": {
            "frames": sum(len(recorded[s]) + outside[s] for s in _IDS),
            "out_of_limits": sum(outside.values()),
            "by_side": {s: dict(frames=len(recorded[s]) + outside[s], out_of_limits=outside[s],
                                **_geometry(recorded[s])) for s in _IDS},
            "excluded_adjacent_pairs": excluded,
        },
        "method": "Adjacent rows only. Exclusions are disjoint in listed order. Same arm, "
                  "0 < dt <= 100 ms, both endpoints within URDF limits. No clipping. "
                  "Seed is the previous recorded command for both methods. Goal is current "
                  "command FK from base_footprint to the side TCP. Torso fixed at zero for "
                  "a common model frame, no torso measurements. Changed means any axis differs.",
        "scoring": "Independent URDF-chain FK within 1 mm and 0.005 rad, and URDF limits. "
                   "Error and jump statistics use accepted poses. A step >0.15 rad "
                   "on any axis indicates a possible branch jump. Small requests are within "
                   "25 mm and 0.10 rad. The IK test does not enforce clearance.",
        "clearance": f"{CollisionChecker.version}, sampled endpoints only, active arm against "
                     "upper torso, excluding shoulder mount and socket. Uncalibrated geometry. "
                     "Every finite in-limit candidate is checked regardless of FK error. "
                     "Warnings are split by the previous recorded command's clearance. "
                     "Target comparisons use the current recorded command.",
        "arm_arm": "unavailable",
        "new_warning_probe": {
            "scope": "Exploratory, same development data, active arm vs torso only. "
                     "Reproject null-space trials at new refined warnings. Require >20.5 mm "
                     "at goal and >20 mm at 129 interpolated poses. No continuity between trials. "
                     "Neither solver result nor any controller is modified.",
            "attempted": len(probes), "found": len(found),
            "min_endpoint_mm": min((p["endpoint_mm"] for p in found), default=None),
            "min_sampled_mm": min((p["sampled_min_mm"] for p in found), default=None),
            **{f"max_{key}": max((p[key] for p in found), default=None)
               for key in ("position_mm", "rotation_rad", "step_rad")},
        },
        "all": _summary(pairs),
        "changed_only": _summary([p for p in pairs if p["step"] > 0]),
        "by_side": {s: _summary([p for p in pairs if p["side"] == s]) for s in _IDS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Local JSON lines with stamp and positions")
    parser.add_argument("--output", type=Path, default=Path("evidence/command_replay.json"))
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate summary destination")
    report = benchmark(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
