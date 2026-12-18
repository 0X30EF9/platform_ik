"""TY2 passive shadow. No transport, controller, or actuation interface.

Use a closed rosbag, or feed read-only /arm/status and optional /arm/cmd_ctrl
rosbridge JSON envelopes on stdin. Only scalar diagnostics leave the observer.
"""
import argparse
from collections import Counter, deque
from hashlib import file_digest
import json
from pathlib import Path
import sys
from time import time_ns

import numpy as np

from . import refine
from .bag_feedback import JOINT_IDS, bag_diagnostics, read_commands, read_feedback, received_samples
from .collision import CollisionChecker
from .guard import review_segment
from .tianxing_ik import TianxingArmIK

MAX_AGE_S = .010
CLEARANCE_M = .020
SOLVERS = {"original": refine._original, "refined": refine.solve}
GROUPS = ("arm_arm", "arm_torso")


def _stats(values):
    if not len(values):
        return None
    return {"mean": float(np.mean(values)), "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values))}


def align(status_times, command_times):
    """Latest command at or before each status stamp, never extrapolate the file."""
    times, commands = (np.asarray(x, dtype=float) for x in (status_times, command_times))
    for series in times, commands:
        if (series.ndim != 1 or not len(series) or not np.isfinite(series).all()
                or (np.diff(series) <= 0).any()):
            raise ValueError("Missing, invalid or non-increasing source time")
    index = np.searchsorted(commands, times, side="right") - 1
    overlap = (index >= 0) & (times <= commands[-1])
    fresh = overlap & ((times - commands[index]) <= MAX_AGE_S)
    return np.where(fresh, index, -1), int(np.count_nonzero(overlap & ~fresh))


class Shadow:
    """One worker. Each candidate starts from the same measured pair, never a prior IK."""

    def __init__(self, *, active=False):
        self.checker = CollisionChecker()
        self.active = None
        if active:
            from .avoidance import ActiveIK
            self.active = ActiveIK(checker=self.checker)
        self.arms = [TianxingArmIK(side, refine.URDF) for side in ("left", "right")]
        # Unobserved torso. Both TCPs and all shapes share one rigid root.
        # Use the same arbitrary frame for goals and FK. No world-frame claim.
        self.gauge = np.zeros(4)
        self.body = dict(zip(refine.TORSO, self.gauge))
        self.previous = {}

    def _residual(self, pair, targets):
        errors = [refine._error(refine._fk(a, q, self.gauge)[0], goal)
                  for a, q, goal in zip(self.arms, np.split(pair, 2), targets)]
        pos, rot = np.max(errors, axis=0)
        return {"tcp_mm": float(pos * 1000), "rotation_mrad": float(rot * 1000)}

    def _candidate(self, name, solver, measured, targets):
        previous = self.previous.pop(name, None)
        try:
            if name == "active":
                result = self.active.solve_pair(measured, self.gauge, targets)
                if result.q is None:
                    return {"reason": result.reason, "adjusted": False}
                q = result.q
            else:
                pair = [solver(a, seed.copy(), self.gauge, goal.copy()) for a, seed, goal in
                        zip(self.arms, np.split(measured, 2), targets)]
                if any(x is None for x in pair):
                    return {"reason": "unsolved"}
                q = np.asarray(pair, dtype=float)
                if q.shape != (2, 7):
                    return {"reason": "invalid"}
                q = q.ravel()
            if q.shape != (14,) or not np.isfinite(q).all():
                return {"reason": "invalid"}
            candidate = self.checker.check(q)
            row = self._residual(q, targets)
            if name == "active":
                row["adjusted"] = result.adjusted
            row["delta_rad"] = float(np.max(np.abs(q - measured)))
            row["min_limit_margin_rad"] = min(float(a._limit_margin(v))
                                              for a, v in zip(self.arms, np.split(q, 2)))
            for group in GROUPS:
                row[group + "_mm"] = getattr(candidate, group).distance_m * 1000
            verdict = review_segment(self.checker, measured, q, clearance_m=CLEARANCE_M)
            reason = verdict.reason
            if not verdict.accepted and verdict.worst is not None:
                closest = min((verdict.worst.arm_arm, verdict.worst.arm_torso),
                              key=lambda item: item.distance_m)
                row.update(sampled_min_mm=closest.distance_m * 1000,
                           nearest_pair=closest.geometries, at_fraction=verdict.fraction)
            if verdict.accepted:
                if row["delta_rad"] > refine.SMALL_JOINT:
                    reason = "branch_jump"
                elif (row["tcp_mm"] > 1000 * refine.POS_TOL
                      or row["rotation_mrad"] > 1000 * refine.ROT_TOL):
                    reason = "residual"
                else:
                    if previous is not None:
                        row["adjacent_delta_rad"] = float(np.max(np.abs(q - previous)))
                    self.previous[name] = q
            return dict(row, reason=reason)
        except (ArithmeticError, ValueError, TypeError, RuntimeError, np.linalg.LinAlgError):
            return {"reason": "invalid"}

    def observe(self, measured, reference=None):
        """Report measured distances and, only with a reference, paired IK residuals."""
        actual = self.checker.check(measured)
        row = {}
        for group in GROUPS:
            d = getattr(actual, group)
            row[group + "_mm"] = d.distance_m * 1000
            row[group + "_pair"] = d.geometries
        if reference is None:
            self.previous.clear()
            return row
        self.checker.check(reference)  # Reject malformed or out-of-limit recorded inputs.
        goals = [a.forward(q, self.body) for a, q in zip(self.arms, np.split(reference, 2))]
        row.update(self._residual(measured, goals))
        row["joint_error_rad"] = float(np.max(np.abs(measured - reference)))
        for name, solver in SOLVERS.items():
            row[name] = self._candidate(name, solver, measured, goals)
        if self.active is not None:
            row["active"] = self._candidate("active", None, measured, goals)
        return row


def summarize(rows):
    """No timestamps, raw targets, encoder vectors or candidate vectors in output."""
    report = {}
    for group in GROUPS:
        metric = group + "_mm"
        nearest = min(rows, key=lambda r: r[metric])
        report[group] = {
            "min_mm": nearest[metric], "closest": nearest[group + "_pair"],
            "overlap_frames": sum(r[metric] <= 0 for r in rows),
            "at_or_below_clearance": sum(r[metric] <= CLEARANCE_M * 1000 for r in rows),
        }
    paired = [r for r in rows if "original" in r]
    report["paired_frames"] = len(paired)
    report["measured_vs_reference"] = {
        field: _stats([r[field] for r in paired])
        for field in ("tcp_mm", "rotation_mrad", "joint_error_rad")}
    names = list(SOLVERS)
    if paired and "active" in paired[0]:
        names.append("active")
    for name in names:
        candidates = [r[name] for r in paired]
        valid = [r for r in candidates if r["reason"] == "clear"]
        report[name] = {
            "decisions": dict(Counter(r["reason"] for r in candidates)),
            "accepted": len(valid),
            "accepted_pairs_only": {
                **{field: _stats([r[field] for r in valid if field in r]) for field in
                   ("tcp_mm", "rotation_mrad", "delta_rad", "adjacent_delta_rad")},
                **{field: min((r[field] for r in valid), default=None)
                   for field in ("min_limit_margin_rad", "arm_arm_mm", "arm_torso_mm")},
            },
        }
    if "active" in names:
        report["active"]["adjusted"] = sum(r["active"].get("adjusted", False) for r in paired)
        report["active"]["rescued_refined_rejections"] = sum(
            r["refined"]["reason"] != "clear" and r["active"]["reason"] == "clear" for r in paired)
    both = [r for r in paired if all(r[k]["reason"] == "clear" for k in SOLVERS)]
    report["both_accepted"] = len(both)
    report["paired_tcp_mm"] = {
        k: _stats([r[k]["tcp_mm"] for r in both]) for k in SOLVERS}
    return report


def _digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def replay(path, *, active=False):
    before = _digest(path)
    times, measured = read_feedback(path)
    commands, targets = read_commands(path)
    diagnostics = bag_diagnostics(path)
    mirrored = arrival_replay(path, active=active)
    if before != _digest(path):
        raise ValueError("Source changed during read")
    indices, stale = align(times, commands)
    used = indices >= 0
    observer = Shadow(active=active)
    rows = [observer.observe(q, targets[i] if i >= 0 else None)
            for q, i in zip(measured, indices)]
    return {
        "source": "closed TY2 rosbag, Header.stamp, arm feedback and cmd_ctrl",
        "sha256": before, "urdf_sha256": observer.checker.urdf_sha256,
        "geometry": observer.checker.version, "clearance_mm": CLEARANCE_M * 1000,
        "solvers": ["tianyi-lm-3.1.0", "refine.solve"] + (["ActiveIK"] if active else []),
        "torso_observed": False, "reference": "FK of recorded joint target in common frame",
        "scope": "worse arm per frame, numerical IK only, no hardware execution",
        "diagnostics": diagnostics, "stale_in_overlap": stale,
        "max_age_ms": 1000 * MAX_AGE_S,
        "paired_age_ms": _stats(1000 * (times[used] - commands[indices[used]])),
        "arrival_order_audit": mirrored,
        **summarize(rows),
    }


def _message(envelope):
    """Whitelist the two incoming rosbridge payloads. Never accept service requests."""
    topic, msg = envelope["topic"], envelope["msg"]
    if envelope["op"] != "publish" or topic not in ("/arm/status", "/arm/cmd_ctrl"):
        raise ValueError("Unexpected input")
    stamp = msg["header"]["stamp"]
    sec, ns = stamp["sec"], stamp["nanosec"]
    if type(sec) is not int or type(ns) is not int or sec < 0 or not 0 <= ns < 10**9:
        raise ValueError("Invalid source timestamp")
    status = topic == "/arm/status"
    motors = msg["status" if status else "cmds"]
    if not isinstance(motors, list) or len(motors) != len(JOINT_IDS):
        raise ValueError("Expected two complete arms")
    values = {}
    for joint in motors:
        key, position = joint["name"], joint["pos"]
        if (type(key) is not int or key not in JOINT_IDS or key in values
                or type(position) not in (int, float) or not np.isfinite(float(position))):
            raise ValueError("Invalid motor sample")
        if status and (type(joint["error"]) is not int or joint["error"] != 0):
            raise ValueError("Motor fault")
        values[key] = position
    return topic, sec * 10**9 + ns, np.array([values[k] for k in JOINT_IDS], dtype=float)


class Stream:
    """Read-only line consumer for an existing, clock-synchronised telemetry mirror."""

    def __init__(self, *, active=False):
        self.shadow = Shadow(active=active)
        self.latest = {}
        self.references = deque(maxlen=32)

    def accept(self, line, now_ns):
        try:
            if len(line) > 65536:
                raise ValueError("Oversized message")
            sample = _message(json.loads(line))
        except (KeyError, ValueError, ArithmeticError, RuntimeError, TypeError) as error:
            self.references.clear()
            self.shadow.previous.clear()
            raise ValueError("Rejected invalid telemetry envelope") from error
        return self._ingest(*sample, now_ns)

    def _ingest(self, topic, stamp, q, now_ns):
        try:
            if not 0 <= now_ns - stamp <= 100_000_000:
                raise ValueError("Stale reading or clock mismatch")
            previous = self.latest.get(topic, 0)
            if stamp <= previous:
                raise ValueError("Non-increasing source time")
            self.latest[topic] = stamp
            if topic == "/arm/cmd_ctrl":
                self.shadow.checker.check(q)
                self.references.append((stamp, q))
                return None
            if stamp - previous > 100_000_000:
                self.shadow.previous.clear()
            # A newer command can arrive before an older status message.
            # Use only targets already received AND valid at the status time.
            for reference_stamp, reference in reversed(self.references):
                age = stamp - reference_stamp
                if 0 <= age <= round(MAX_AGE_S * 1e9):
                    row = self.shadow.observe(q, reference)
                    return dict(row, paired=True, reference_age_ms=age / 1e6)
            return dict(self.shadow.observe(q), paired=False, reference_age_ms=None)
        except (KeyError, ValueError, ArithmeticError, RuntimeError, TypeError) as error:
            self.references.clear()
            self.shadow.previous.clear()
            raise ValueError("Rejected invalid, faulty or unsynchronised telemetry") from error


def arrival_replay(path, *, active=False):
    """Exercise the stdin state machine with recorded arrival times, no transport."""
    mirror = Stream(active=active)
    rows, future, rejected = [], 0, 0
    for now, topic, stamp, q in received_samples(path):
        if topic == "/arm/status" and mirror.latest.get("/arm/cmd_ctrl", 0) > stamp:
            future += 1
        try:
            row = mirror._ingest(topic, stamp, q, now)
        except ValueError:
            rejected += 1
            continue
        if row is not None:
            rows.append(row)
    if not rows:
        return {"rejected_events": rejected, "status_frames": 0}
    audit = summarize(rows)
    return {**({"active": audit["active"]} if "active" in audit else {}),
            "status_frames": len(rows), "rejected_events": rejected,
            "newer_target_already_received": future,
            "paired_frames": audit["paired_frames"], "both_accepted": audit["both_accepted"],
            "paired_tcp_mm": audit["paired_tcp_mm"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bag", type=Path, help="Closed .db3 file")
    source.add_argument("--stdin", action="store_true", help="Fresh JSON envelopes, one per line")
    parser.add_argument("--active", action="store_true", help="Also score guarded active IK")
    parser.add_argument("--output", type=Path, help="Optional summary JSON for a closed bag")
    args = parser.parse_args()
    if args.bag:
        if args.output and (args.output.resolve() == args.bag.resolve()
                            or args.output.suffix.lower() != ".json"):
            parser.error("Use a separate JSON summary destination")
        report = json.dumps(replay(args.bag, active=args.active), indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(report + "\n", encoding="utf-8")
        else:
            print(report)
        return
    if args.output:
        parser.error("Stream diagnostics only go to stdout")
    stream = Stream(active=args.active)
    while line := sys.stdin.buffer.readline(65537):
        try:
            row = stream.accept(line, time_ns())
        except ValueError:
            row = {"rejected": True}
        if row is not None:
            print(json.dumps(row, allow_nan=False), flush=True)
        if len(line) > 65536:
            raise SystemExit("Oversized telemetry record")


if __name__ == "__main__":
    main()
