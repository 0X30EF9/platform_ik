"""Synthetic TY2 upper-body stress checks. Run python -B -m ik.tianyi.collision_eval.

Distances refer to the same approximate capsules throughout. Agreement between
algorithms cannot validate their dimensions or establish hardware safety.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import coal
import scipy
from scipy.spatial.transform import Rotation

from .collision import CollisionChecker, _arm, _TORSO
from .guard import review_segment
from .refine import URDF
from .tianxing_ik import ARM_JOINTS, TORSO_JOINTS

JOINTS = (*ARM_JOINTS["left"], *ARM_JOINTS["right"], *TORSO_JOINTS)
POSE_SEED, PATH_SEED = 19472, 2477
CLEARANCE, BUDGET = .020, 256
GRID_SIZE = 1025


def _segments(joints, states):
    """FK from raw XML with NumPy/SciPy, independent of Pinocchio placement."""
    parent = {j.find("child").get("link"): j for j in joints.values()}

    @lru_cache(None)
    def pose(link):
        if link == "base_footprint":
            return np.eye(3), np.zeros(3)
        joint = parent[link]
        r, p = pose(joint.find("parent").get("link"))
        origin = joint.find("origin")
        offset = np.fromstring(origin.get("xyz"), sep=" ")
        rotation = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        if joint.get("type") != "fixed":
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            theta = states[:, JOINTS.index(joint.get("name"))]
            rotation = rotation @ Rotation.from_rotvec(theta[:, None] * axis).as_matrix()
        return r @ rotation, p + r @ offset

    segments = {}
    for shape in _arm("left") + _arm("right") + _TORSO:
        r, p = pose(shape.link)
        segments[shape.name] = (p + r @ shape.start, r @ np.subtract(shape.end, shape.start),
                                shape.radius)
    pose.cache_clear()
    return segments


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _endpoint(point, base, axis):
    w = point - base
    fraction = np.clip(_dot(w, axis) / _dot(axis, axis), 0., 1.)
    return np.linalg.norm(w - fraction[:, None] * axis, axis=1)


def _distance(first, second):
    """Four endpoint projections plus the common normal for two finite segments."""
    x, u, rx = first
    y, v, ry = second
    w, normal = x - y, np.cross(u, v)
    square = _dot(normal, normal)
    # Parallel segments attain their minimum at an endpoint projection.
    denom = np.where(square > 0., square, np.inf)
    s = _dot(np.cross(v, w), normal) / denom
    t = _dot(np.cross(u, w), normal) / denom
    inside = (0. < s) & (s < 1.) & (0. < t) & (t < 1.)
    interior = np.where(inside, np.abs(_dot(w, normal)) / np.sqrt(denom), np.inf)
    return np.minimum.reduce([interior, _endpoint(x, y, v), _endpoint(x + u, y, v),
                              _endpoint(y, x, u), _endpoint(y + v, x, u)]) - rx - ry


def _distances(checker, q, torso=None):
    report = checker.check(q, torso)
    return report.arm_arm.distance_m, report.arm_torso.distance_m


def _pose_audit(checker, joints, lo, hi):
    states = np.random.default_rng(POSE_SEED).uniform(lo, hi, (5000, len(lo)))
    segments = _segments(joints, states)
    pairs = checker.pairs["arm_arm"] + checker.pairs["arm_torso"]
    expected = np.column_stack([_distance(segments[a], segments[b]) for a, b in pairs])
    split = len(checker.pairs["arm_arm"])
    expected_min = np.column_stack([expected[:, :split].min(1), expected[:, split:].min(1)])
    measured, minima = np.empty_like(expected), np.empty_like(expected_min)
    # Inspect all native results immediately after each check, before they are reused.
    for i, q in enumerate(states):
        minima[i] = _distances(checker, q[:14], q[14:])
        measured[i] = [r.min_distance for group in (checker._arms, checker._body)
                       for r in group.data.distanceResults]
    return {
        "seed": POSE_SEED, "poses_uniform_inside_urdf_limits": len(states),
        "method": "Shared capsule definitions and pair list. XML FK + NumPy segment distances "
                  "compared with Pinocchio + Coal for every pair and both reported minima.",
        "pair_comparisons": int(expected.size),
        "max_pair_error_m": float(np.max(np.abs(measured - expected))),
        "max_minimum_error_m": float(np.max(np.abs(minima - expected_min))),
        "overlap_disagreements": int(np.count_nonzero((expected <= 0) != (measured <= 0))),
        "clearance_disagreements": int(np.count_nonzero((expected <= CLEARANCE)
                                                         != (measured <= CLEARANCE))),
    }


def counterexamples():
    """Endpoint-only and endpoint-plus-midpoint screening both miss overlaps."""
    mid = np.array([-1.57, 0., -1.57, -1.57, 0., 0., 0., -1.57, 0., 1.57, -1.57, 0., 0., 0.])
    delta = np.zeros(14)
    delta[[0, 7]] = [.40, -.40]
    yield "arm_arm_half", mid - delta, mid + delta
    delta[[0, 7]] = [.30, -.30]
    yield "arm_arm_quarter", mid - delta, mid + 3 * delta
    start = np.array([-.6, 0., -1.57, -1.57, 0., 0., 0., 0., -1.18, 0., -1.3, 0., -.13, .18])
    end = start.copy()
    end[0] = 1.8
    yield "arm_torso_quarter", start, end


def _examples(checker):
    examples = {}
    for name, start, end in counterexamples():
        result = review_segment(checker, start, end, clearance_m=CLEARANCE, max_checks=BUDGET)
        samples = {str(t): _distances(checker, start + t * (end - start))
                   for t in (0., .25, .5, 1.)}
        group, position = name.rsplit("_", 1)
        collision = samples["0.25" if position == "quarter" else "0.5"]
        collision_distance = collision[0] if group == "arm_arm" else collision[1]
        if (min(*samples["0.0"], *samples["1.0"]) <= CLEARANCE
                or (position == "quarter" and min(samples["0.5"]) <= CLEARANCE)
                or collision_distance >= 0 or result.accepted
                or result.reason != group + "_overlap"):
            raise AssertionError(f"Unexpected counterexample result: {name}")
        examples[name] = {
            "start_rad": start.tolist(), "end_rad": end.tolist(),
            "fraction_to_arm_arm_and_arm_torso_m": samples,
            "accepted": result.accepted, "reason": result.reason, "checks": result.checks,
        }
    return examples


def _paths(checker, lo, hi):
    rng = np.random.default_rng(PATH_SEED)
    for _ in range(128):
        start = rng.uniform(lo, hi)
        yield "local", start, np.clip(start + rng.uniform(-.12, .12, 14), lo, hi)
    anchors = list(counterexamples())[1:]
    for kind, n in (("independent", 128), ("perturbed_crossings", 64)):
        for i in range(n):
            for _ in range(1000):
                if kind == "independent":
                    pair = rng.uniform(lo, hi, (2, 14))
                else:
                    _, a, b = anchors[i % len(anchors)]
                    pair = np.clip(np.stack((a, b)) + rng.uniform(-.06, .06, (2, 14)), lo, hi)
                if all(min(_distances(checker, q)) > CLEARANCE for q in pair):
                    break
            else:
                raise RuntimeError(f"No clear endpoints found for {kind} path {i}")
            yield kind, *pair


def _path_audit(checker, lo, hi):
    counts, reasons, checks = {}, {}, {}
    accepted_minima = []
    digest = hashlib.sha256()
    for kind, start, end in _paths(checker, lo, hi):
        digest.update(np.asarray([start, end], dtype="<f8").tobytes())
        result = review_segment(checker, start, end, clearance_m=CLEARANCE, max_checks=BUDGET)
        if result.reason == "invalid" or result.checks > BUDGET:
            raise AssertionError(f"Invalid segment review for {kind} path")
        dense = np.array([_distances(checker, q) for q in np.linspace(start, end, GRID_SIZE)])
        if result.accepted:
            accepted_minima.append(float(dense.min()))
        violation = bool(dense.min() <= CLEARANCE)
        endpoints_clear = bool(dense[[0, -1]].min() > CLEARANCE)
        counts.setdefault(kind, Counter()).update({
            "paths": 1, "accepted": int(result.accepted),
            "unresolved": int(result.reason == "unresolved"),
            "sampled_overlap": int(dense.min() <= 0),
            "sampled_clearance_violation": int(violation),
            "clear_endpoints_but_sampled_violation": int(endpoints_clear and violation),
            "clear_endpoints_but_sampled_overlap": int(endpoints_clear and dense.min() <= 0),
            "accepted_with_sampled_violation": int(result.accepted and violation),
            "rejected_despite_clear_samples": int(not result.accepted and not violation),
        })
        reasons.setdefault(kind, Counter())[result.reason] += 1
        checks.setdefault(kind, []).append(result.checks)
    return {
        "seed": PATH_SEED, "input_sha256": digest.hexdigest(),
        "sampling": "Joint-linear paths, both endpoints included, common torso frame. "
                    "Dense checks can miss between-sample violations. Unresolved paths are rejected.",
        "local": "Uniform start, independent per-axis perturbations within +/-0.12 rad, clipped.",
        "independent": "Two uniform endpoints conditioned on both exceeding the clearance.",
        "perturbed_crossings": "Alternate the two quarter-path examples with independent "
                               "+/-0.06 rad endpoint noise, clipped, retaining clear endpoints.",
        "grid_samples_per_path": GRID_SIZE, "clearance_m": CLEARANCE, "review_budget": BUDGET,
        "lowest_sampled_clearance_on_accepted_paths_m": min(accepted_minima, default=None),
        "groups": {k: {**counts[k], "reasons": reasons[k], "max_checks": max(checks[k]),
                       "median_checks": float(np.median(checks[k]))} for k in counts},
        "totals": {name: sum(row[name] for row in counts.values()) for name in counts["local"]},
    }


def benchmark():
    checker = CollisionChecker()
    joints = {j.get("name"): j for j in ET.parse(URDF).findall("joint")}
    lo, hi = np.array([[float(joints[n].find("limit").get(k)) for n in JOINTS]
                       for k in ("lower", "upper")])
    return {
        "scope": "Synthetic offline checks of approximate upper-body capsules only. "
                 "No physical geometry validation or evidence of hardware safety.",
        "model": checker.version, "urdf_sha256": checker.urdf_sha256,
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                     "pinocchio": pin.__version__, "coal": coal.__version__},
        "pose_audit": _pose_audit(checker, joints, lo, hi),
        "counterexamples": _examples(checker),
        "path_audit": _path_audit(checker, lo[:14], hi[:14]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evidence/collision_eval.json"))
    args = parser.parse_args()
    report = benchmark()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(args.output)
    pose = report["pose_audit"]
    if (max(pose["max_pair_error_m"], pose["max_minimum_error_m"]) > 1e-8
            or pose["overlap_disagreements"] or pose["clearance_disagreements"]
            or not report["path_audit"]["totals"]["accepted"]
            or report["path_audit"]["totals"]["accepted_with_sampled_violation"]):
        raise SystemExit("TY2 geometry or path review regression")
