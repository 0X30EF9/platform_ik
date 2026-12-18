"""TY2 single-arm pose refinement and paired offline comparison.

The requested TCP is in base_footprint. Angles are radians, distances metres.
This module returns kinematic candidates only. It does not check collisions,
loads, velocities or path feasibility. Run python -B -m ik.tianyi.refine to benchmark.
"""

import hashlib
import json
import time
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

POS_TOL = 0.001
ROT_TOL = 0.005
SMALL_POS = 0.025
SMALL_ROT = 0.10
SMALL_JOINT = 0.15
ROOT = Path(__file__).resolve().parents[2]
URDF = Path(__file__).with_name("tianxing.urdf")
TORSO = ("first_leg_pitch_joint", "second_leg_pitch_joint", "waist_pitch_joint", "waist_yaw_joint")


@lru_cache(maxsize=8)
def _chain(path, model_hash, side, names):
    """Compile this URDF's chain independently of Pinocchio frame IDs."""
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != model_hash:
        raise ValueError("URDF changed since the arm model was built")
    parents = {j.find("child").get("link"): j for j in ET.fromstring(content).findall("joint")}
    link = f"{side}_tcp_link"
    chain = []
    while link != "base_footprint":
        joint = parents[link]
        chain.append(joint)
        link = joint.find("parent").get("link")
    chain.reverse()
    origin = np.tile(np.eye(4), (len(chain), 1, 1))
    axes = np.zeros((len(chain), 3))
    active, order = [], []
    for i, joint in enumerate(chain):
        xyz = joint.find("origin")
        origin[i, :3, 3] = np.fromstring(xyz.get("xyz"), sep=" ")
        rpy = np.fromstring(xyz.get("rpy"), sep=" ")
        origin[i, :3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        if joint.get("type") == "revolute":
            active.append(i)
            order.append(joint.get("name"))
            axes[i] = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        elif joint.get("type") != "fixed":
            raise ValueError("Unexpected joint in TY2 TCP chain")
    if tuple(order) != TORSO + names:
        raise ValueError(f"Unexpected joint order for {side} TCP")
    shoulder = active[4]
    reach = float(np.linalg.norm(origin[shoulder + 1:, :3, 3], axis=1).sum())
    return origin, axes, active, shoulder, reach


def _fk(arm, q, torso):
    """Independent URDF FK. Also return a conservative shoulder reach bound."""
    origin, axes, active, shoulder, reach = _chain(
        arm.urdf_path, arm.model_sha256, arm.side, tuple(arm.q_joint_names)
    )
    angles = np.zeros(len(origin))
    angles[active] = np.concatenate((torso, q))
    local = origin.copy()
    rot = Rotation.from_rotvec(axes * angles[:, None]).as_matrix()
    local[:, :3, :3] = origin[:, :3, :3] @ rot
    world = np.eye(4)
    for i, transform in enumerate(local):
        world = world @ transform
        if i == shoulder:
            center = world[:3, 3]
    return world, center, reach


def _error(actual, target):
    distance = np.linalg.norm(actual[:3, 3] - target[:3, 3])
    angle = Rotation.from_matrix(actual[:3, :3].T @ target[:3, :3]).magnitude()
    return float(distance), float(angle)


def _in_limits(q, lo, hi):
    return q.shape == lo.shape and bool(np.all((q >= lo) & (q <= hi)))


def _refine(arm, start, torso, target, lo, hi, *, polish=False):
    """Use the original TY2 residual/Jacobian with a bounded local LM step.

    Avoid moving along the redundant direction just to increase limit margin.
    When an axis saturates, solve for the remaining residual on the free axes.
    """
    q = start.copy()
    full = arm.neutral.copy()
    full[arm.torso_indices] = torso
    args = (full, target[:3, 3], target[:3, :3])
    evaluate = arm._eval_pose_and_jac
    damping = 1e-4
    residual, jac, dp, dr, cost = evaluate(q, *args, True)
    pos_tol, rot_tol = (5e-10, 5e-10) if polish else (1e-6, 5e-6)
    for _ in range(7 if polish else 32):
        if dp <= pos_tol and dr <= rot_tol:
            break
        # Box-constrained correction. The trust region limits linearization
        # error even when the initial pose is far from the goal.
        low = np.maximum(lo - q, -0.30)
        high = np.minimum(hi - q, 0.30)
        step = np.zeros(7)
        free = np.ones(7, dtype=bool)
        for _ in range(7):
            j = jac[:, free]
            rhs = j.T @ (residual - jac @ step)
            change = np.linalg.solve(j.T @ j + damping * np.eye(j.shape[1]), rhs)
            trial = step.copy()
            trial[free] = change
            clipped = np.clip(trial, low, high)
            violation = np.abs(clipped - trial)
            k = int(violation.argmax())
            if violation[k] == 0:
                step = clipped
                break
            step[k] = clipped[k]
            free[k] = False
        if np.max(np.abs(step)) < 1e-10:
            break
        candidate = np.clip(q + step, lo, hi)
        updated = evaluate(candidate, *args, True)
        if updated[-1] < cost:
            q = candidate
            residual, jac, dp, dr, cost = updated
            damping = max(damping * 0.3, 1e-7)
        else:
            damping *= 10
            if damping > 1e4:
                break
    return q


def _original(arm, seed, torso, target):
    result = arm.solve(target, seed, dict(zip(TORSO, torso)))
    return np.asarray(result["positions"], dtype=float) if result["success"] else None


def solve_pose(arm, seed, torso, target, *, extra_recovery=False):
    """Return a verified TY2 q[7] or None for a malformed or unsolved request.

    For TCP steps up to 25 mm AND 0.10 rad each joint must remain within
    0.15 rad of seed. This continuity rule is independent of elapsed time.
    """
    try:
        seed, torso, target = (np.asarray(x, dtype=float) for x in (seed, torso, target))
    except (TypeError, ValueError, OverflowError):
        return None
    torso_lo = arm.model.lowerPositionLimit[arm.torso_indices]
    torso_hi = arm.model.upperPositionLimit[arm.torso_indices]
    if (not _in_limits(seed, arm.lower, arm.upper) or not _in_limits(torso, torso_lo, torso_hi)
            or target.shape != (4, 4) or not np.isfinite(target).all()):
        return None
    rot = target[:3, :3]
    if (not np.allclose(target[3], (0, 0, 0, 1), atol=1e-9, rtol=0)
            or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-7, rtol=0)
            or np.linalg.det(rot) <= 0):
        return None

    pose, shoulder, reach = _fk(arm, seed, torso)
    if np.linalg.norm(target[:3, 3] - shoulder) > reach + POS_TOL:
        return None
    dp, dr = _error(pose, target)
    if dp <= 1e-6 and dr <= 5e-6:
        return seed.copy()
    small = dp <= SMALL_POS and dr <= SMALL_ROT
    lo, hi = arm.lower, arm.upper
    if small:
        lo = np.maximum(lo, seed - SMALL_JOINT)
        hi = np.minimum(hi, seed + SMALL_JOINT)

    def score(q):
        if q is None or not _in_limits(q, lo, hi):
            return np.inf
        dp, dr = _error(_fk(arm, q, torso)[0], target)
        return max(dp / POS_TOL, dr / ROT_TOL)

    try:
        q = _refine(arm, seed, torso, target, lo, hi)
        error = score(q)
        # The original multi-start LM may select a distant redundant branch.
        # Do not switch branches after a failed bounded tracking step.
        if small:
            return q if error <= 1 else None
        if error > 0.05:
            fallback = _original(arm, seed, torso, target)
            if score(fallback) <= 1:
                polished = _refine(arm, fallback, torso, target, lo, hi)
                for candidate in (fallback, polished):
                    candidate_error = score(candidate)
                    if candidate_error < error:
                        q, error = candidate, candidate_error
        if error > 1:
            # Retry the original, target-independent posture bank with the
            # bounded update. The original nullspace motion can lock an axis.
            # All local tracking requests have returned above. Only a distant
            # failed pose may try the eight additional elbow postures.
            bank = arm._extra_seeds
            if extra_recovery:
                bank = [*bank, *arm._diversity_seeds]
            for posture in bank:
                q = _refine(arm, posture, torso, target, lo, hi)
                error = score(q)
                if error <= 1:
                    break
            else:
                return None
        margin = arm._limit_margin(q)
        if margin < 0.05:
            # Improve a near-limit endpoint locally, checking the resulting
            # clearance and precision again after the original nullspace step.
            full = arm.neutral.copy()
            full[arm.torso_indices] = torso
            shifted, *_ = arm._polish_limit_margin(
                q, seed, full, target[:3, 3], target[:3, :3], 2e-4, 1e-3, steps=2
            )
            candidate = _refine(arm, shifted, torso, target, lo, hi)
            if (np.max(np.abs(candidate - q)) <= 0.20
                    and arm._limit_margin(candidate) > margin + 1e-4
                    and score(candidate) <= max(error, .001)):
                return candidate
        return q
    except (np.linalg.LinAlgError, FloatingPointError):
        return None


# Stop improving once there is useful headroom. The limit is a preference
# (radians), never an excuse to lose a valid pose or move a resting arm.
MARGIN_TARGET = 0.08
RECOVERY_STEP = 0.005  # Extra elbow-room only for smaller-than-this steps.


def _null_move(q, axis, lower, upper, lo, hi, radius):
    """Maximise the smallest joint clearance on q + alpha * axis.

    For slope w_i = |axis_i| the two distances after a step are
    a_i + w_i*alpha and b_i - w_i*alpha. A margin m is attainable iff
    all its lower bounds on alpha are <= all its upper bounds. Taking
    pairwise intersections also accounts for ties between limiting joints.
    Pick the shortest move attaining the capped optimum. No QP dependency.
    """
    w = np.abs(axis)
    moving = w > 1e-10
    if not moving.any():
        return np.zeros_like(q)
    direction = np.where(axis >= 0, 1, -1)
    a = np.where(direction > 0, q - lower, upper - q)
    b = np.where(direction > 0, upper - q, q - lower)
    x = np.where(direction > 0, q - lo, hi - q)
    y = np.where(direction > 0, hi - q, q - lo)
    fixed = np.minimum(a[~moving], b[~moving]).min(initial=MARGIN_TARGET)
    a, b, w = a[moving], b[moving], w[moving]
    left = -min(radius, np.min(x[moving] / w))
    right = min(radius, np.min(y[moving] / w))
    cross = (a[:, None] * w + w[:, None] * b) / (w[:, None] + w)
    margin = min(fixed, cross.min(), np.min(a + w * right), np.min(b - w * left))
    alpha = np.clip(0., np.max((margin - a) / w), np.min((b - margin) / w))
    return np.clip(alpha, left, right) * axis


def _increase_margin(arm, seed, torso, target, solution, small):
    """Trace a short part of the redundant branch, reproject and FK-check."""
    step = float(np.max(np.abs(solution - seed)))
    if step < 1e-7:
        return solution
    if small:
        # Freezing the largest moving joint can force a different axis into
        # its stop. Allow tiny movements to grow only near a limit. Fade
        # recovery out both at rest and as clearance returns.
        pressure = np.clip((.025 - arm._limit_margin(solution)) / .016, 0., 1.)
        flex = min(max(0., RECOVERY_STEP - step), .4 * step) * pressure
        budget = min(.004, .75 * step)
    else:
        # Untimed point goals are not trajectory commands.
        flex = min(.12, .5 * step)
        budget = min(.45, step)
    lo = np.maximum.reduce((arm.lower, seed - (step + flex), solution - budget))
    hi = np.minimum.reduce((arm.upper, seed + (step + flex), solution + budget))
    lo, hi = np.minimum(lo, solution), np.maximum(hi, solution)
    start_pos, start_rot = _error(_fk(arm, solution, torso)[0], target)
    full = arm.neutral.copy()
    full[arm.torso_indices] = torso
    q = solution
    for _ in range(1 if small else 4):
        before = arm._limit_margin(q)
        if before >= MARGIN_TARGET - 1e-5:
            break
        jac = arm._eval_pose_and_jac(q, full, target[:3, 3], target[:3, :3], True)[1]
        _, sigma, vt = np.linalg.svd(jac, full_matrices=True)
        # A singular task can have several null directions. Do not let an
        # arbitrary choice of SVD basis change a previously valid command.
        if sigma[-1] <= 1e-7 * sigma[0]:
            break
        delta = _null_move(q, vt[-1], arm.lower, arm.upper, lo, hi, .18)
        if np.max(np.abs(delta)) < 1e-7:
            break
        for scale in (1., .5, .25):
            trial = np.clip(q + scale * delta, lo, hi)
            corrected = _refine(arm, trial, torso, target, lo, hi, polish=True)
            if not _in_limits(corrected, lo, hi) or arm._limit_margin(corrected) <= before + 1e-8:
                continue
            dp, dr = _error(_fk(arm, corrected, torso)[0], target)
            if dp <= max(start_pos, 1e-9) and dr <= max(start_rot, 1e-9):
                q = corrected
                break
        else:
            break
    return q


def solve(arm, seed, torso, target):
    """Return a bounded, independently verified solution or None. No path planning."""
    q = solve_pose(arm, seed, torso, target, extra_recovery=True)
    if q is None or arm._limit_margin(q) >= MARGIN_TARGET:
        return q
    seed, torso, target = (np.asarray(x, dtype=float) for x in (seed, torso, target))
    if np.array_equal(q, seed):
        return q
    dp, dr = _error(_fk(arm, seed, torso)[0], target)
    try:
        return _increase_margin(arm, seed, torso, target, q, dp <= SMALL_POS and dr <= SMALL_ROT)
    except (np.linalg.LinAlgError, FloatingPointError):
        return q


# Benchmark inputs and output are kept separate from the online solve path.
CASES = ("micro", "general", "near_limit", "near_straight", "independent_seed")
RNG_SEED = 141592  # Fresh paired evaluation after development with seed 420617.
N_PER_GROUP = 24


def _samples(arm, rng):
    """Yield only the request. The FK construction angles never reach a solver."""
    lo, hi = arm.lower, arm.upper
    for kind in CASES:
        for i in range(N_PER_GROUP):
            torso = rng.uniform([-.20, -.25, -.72, -.85], [.45, .60, .24, .85])
            goal = rng.uniform(lo + .08, hi - .08)
            if kind == "near_limit" or (kind == "micro" and i % 2 == 0):
                j = int(rng.integers(7))
                margin = rng.uniform(.002, .025)
                goal[j] = lo[j] + margin if rng.random() < .5 else hi[j] - margin
            if kind == "near_straight":
                goal[3] = rng.uniform(-.025, .025)
            if kind == "independent_seed":
                seed = rng.uniform(lo + .08, hi - .08)
            else:
                width = {"micro": .008, "general": .45,
                         "near_limit": .18, "near_straight": .18}[kind]
                seed = np.clip(goal + rng.uniform(-width, width, 7), lo, hi)
            target = _fk(arm, goal, torso)[0]
            yield kind, i, seed, torso, target


def _stats(data):
    if len(data) == 0:
        return None
    return {label: float(value) for label, value in zip(
        ("median", "p95", "max"), np.percentile(data, [50, 95, 100])
    )}


def _summary(rows):
    ok = [r for r in rows if r["accepted"]]
    small = [r for r in ok if r["small"]]
    return {
        "n": len(rows), "accepted": len(ok), "success_pct": 100 * len(ok) / len(rows),
        "position_mm": _stats([r["dp_mm"] for r in ok]),
        "rotation_rad": _stats([r["dr_rad"] for r in ok]),
        "max_axis_change_rad": _stats([r["step"] for r in ok]),
        "small_requests": sum(r["small"] for r in rows),
        "small_accepted": len(small),
        "small_jumps": sum(r["step"] > SMALL_JOINT + 1e-12 for r in small),
        "margin_below_0.05_rad": sum(r["margin"] < .05 for r in ok),
        "margin_p05_rad": float(np.percentile([r["margin"] for r in ok], 5)) if ok else None,
        "margin_min_rad": min((r["margin"] for r in ok), default=None),
        "wall_ms": _stats([r["ms"] for r in rows]),
    }


def benchmark(rng_seed=RNG_SEED):
    """Paired solvers on the same validated synthetic requests."""
    import platform

    import pinocchio as pin
    import scipy

    from .tianxing_ik import VERSION, TianxingArmIK
    from ik import EndEffectorConfig, GeneralPositionIK, RobotConfig
    from .tianxing_ik import ARM_JOINTS

    # Use one frozen-torso arm for each side. The rigid transform from a
    # measured torso to that model is independent of arm pose. Compute it
    # from the same seed in both frames, never from the unknown goal angles.
    def general(arm, seed, torso, target):
        fixed = models[arm.side]
        zero = fixed.forward_kinematics(seed)[arm.side].to_matrix()
        measured = arm.forward(seed, dict(zip(TORSO, torso)))
        equivalent = zero @ np.linalg.inv(measured) @ target
        result = fixed.solve({arm.side: equivalent}, q_init=seed)
        return result.q if result.success else None

    models = {}
    for side in ("left", "right"):
        ee = EndEffectorConfig(side, side + "_tcp_link", active_joints=tuple(ARM_JOINTS[side]))
        model = GeneralPositionIK(RobotConfig(URDF, (ee,), base_frame="base_footprint"))
        if tuple(model.kinematics.active_joint_names) != tuple(ARM_JOINTS[side]):
            raise ValueError("Unexpected active arm joint order")
        models[side] = model
    sides = ("left", "right")
    methods = {
        "original": _original,
        "main_general": general,
        "before_margin": solve_pose,
        "refined": solve,
    }
    rng = np.random.default_rng(rng_seed)
    digest = hashlib.sha256()
    results = {name: [] for name in methods}
    for side in sides:
        arm = TianxingArmIK(side, URDF)
        # Untimed warmup calls exclude imports, URDF parsing and cache setup.
        torso = np.zeros(4)
        target = _fk(arm, arm.mid + .02, torso)[0]
        for method in methods.values():
            method(arm, arm.mid.copy(), torso.copy(), target.copy())
        for n, (kind, idx, seed, torso, target) in enumerate(_samples(arm, rng)):
            case_id = f"{side}/{kind}/{idx:02}"
            digest.update(case_id.encode())
            for values in (seed, torso, target):
                digest.update(values.astype("<f8").tobytes())
            dp, dr = _error(_fk(arm, seed, torso)[0], target)
            small = dp <= SMALL_POS and dr <= SMALL_ROT
            if kind == "micro" and not small:
                raise ValueError(f"Micro request exceeds Cartesian thresholds: {case_id}")
            # Rotate evaluation order to distribute first-call effects.
            names = list(methods)
            offset = n % len(names)
            for name in names[offset:] + names[:offset]:
                args = arm, seed.copy(), torso.copy(), target.copy()
                start = time.perf_counter_ns()
                q = methods[name](*args)
                ms = (time.perf_counter_ns() - start) / 1e6
                row = dict(case=case_id, side=side, kind=kind, ms=ms,
                           small=small, accepted=False)
                if q is not None and _in_limits(q, arm.lower, arm.upper):
                    dp, dr = _error(_fk(arm, q, torso)[0], target)
                    row.update(accepted=dp <= POS_TOL and dr <= ROT_TOL,
                               dp_mm=1000 * dp, dr_rad=dr, step=float(np.max(np.abs(q - seed))),
                               margin=float(np.minimum(q - arm.lower, arm.upper - q).min()))
                results[name].append(row)
    files = {
        "tianxing.urdf": URDF,
        "tianxing_ik.py": URDF.with_name("tianxing_ik.py"),
        "refine.py": Path(__file__),
        **{f"ik/{name}.py": Path(__file__).parents[1] / f"{name}.py"
           for name in ("config", "kinematics", "position_ik", "types")},
    }
    return {
        "robot": "Tianyi TY2",
        "scope": "Synthetic single-arm pose IK, base_footprint to TCP. No collision or dynamics.",
        "versions": dict(python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__, pinocchio=pin.__version__, original=VERSION),
        "hash_encoding": "SHA-256 of source bytes with LF line endings",
        "sha256": {name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                   for name, path in files.items()},
        "rng_seed": rng_seed, "development_rng_seed": 420617,
        "requests_sha256": digest.hexdigest(),
        "n_per_side_per_group": N_PER_GROUP,
        "inputs": {
            "general": "Goal sampled in joint limits inset 0.08 rad. Seed offset U(-0.45,0.45) per joint.",
            "near_limit": "One joint 0.002 to 0.025 rad from a limit. Seed offsets up to 0.18 rad.",
            "near_straight": "Elbow pitch within 0.025 rad of zero. Seed offsets up to 0.18 rad.",
            "independent_seed": "Independent seed and goal in joint limits inset 0.08 rad.",
            "micro": "Seed offsets up to 0.008 rad. Half of goals include a near-limit joint.",
            "torso": "Four nonzero legal angles per request, fixed for all methods.",
            "bounds": "Only generated seed perturbations are clipped. FK construction angles are withheld.",
        },
        "evaluation": {
            "verification": "Separate URDF chain multiplication with SciPy rotations for all methods.",
            "acceptance": {"position_m": POS_TOL, "angle_rad": ROT_TOL, "within_limits": True},
            "small_step": {"max_position_m": SMALL_POS, "max_angle_rad": SMALL_ROT},
            "jump_if_max_axis_change_above_rad": SMALL_JOINT,
            "margin": "Count accepted poses with any joint less than 0.05 rad from its limit.",
            "preferred_margin_rad": MARGIN_TARGET,
            "recovery": "Additional posture bank only if all earlier starts fail on a non-local goal.",
            "before_margin": "Refinement from 08b1b39 without the additional clearance optimisation.",
            "statistics": "Errors and displacements use accepted solutions. Small jumps count accepted small steps.",
            "timing": "Local wall time for all calls, including failures. Warmed up, rotating order. External scoring excluded.",
        },
        "methods": {
            name: {
                "all": _summary(rows),
                "by_side": {s: _summary([r for r in rows if r["side"] == s]) for s in sides},
                "by_group": {k: _summary([r for r in rows if r["kind"] == k]) for k in CASES},
                "failures": [r["case"] for r in rows if not r["accepted"]],
                "small_jump_cases": [r["case"] for r in rows if r["accepted"] and r["small"]
                                     and r["step"] > SMALL_JOINT + 1e-12],
            }
            for name, rows in results.items()
        },
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    parser.add_argument("--output", type=Path, default=ROOT / "evidence/tianyi.json")
    args = parser.parse_args()
    report = benchmark(args.seed)
    destination = args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v["all"] for k, v in report["methods"].items()}, indent=2))
