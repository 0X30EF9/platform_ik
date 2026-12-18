"""Local, offline TY2 avoidance for successive TCP goals.

Use solve_pair when both arms are observed. solve_arm is an isolated torso
analysis for logs missing the opposite arm. Neither function has a transport.
"""
from dataclasses import dataclass

import numpy as np

from . import refine as ik
from .collision import ArmChecker, CollisionChecker
from .guard import review_arm_segment, review_segment
from .tianxing_ik import TianxingArmIK

# Distances apply to uncalibrated capsules. The hard line matches guard.py.
HARD = .020
INNER = .023
OUTER = .026
LOCAL_STEP = .020
RELEASE_EDGE = .0245
RELEASE_FLOOR = .0215
SIDES = ("left", "right")


@dataclass(frozen=True)
class Result:
    q: np.ndarray | None
    reason: str
    adjusted: bool = False


def _gain(before, after, step):
    """Gradually cancel inward travel. Never move a stationary target."""
    if after >= OUTER or step < 1e-9:
        return 0.
    x = np.clip((OUTER - after) / (OUTER - INNER), 0., 1.)
    attenuation = x * x * (3. - 2. * x)
    inward = max(0., before - after)
    # For a seed already very near the line, recover a little space per
    # moving frame. Bound it by the task increment to avoid a sudden kick.
    extra = min(.00055, .14 * step, max(0., .022 - before))
    return max(0., attenuation * inward + extra - max(0., after - before))


def _clearance_target(distance):
    """Continuous slope on entry and exit, with a soft lower plateau.

    Ramp up over the first millimetre. Then cancel three quarters of each
    further loss, spreading elbow motion over the approach instead of
    concentrating it in a few frames. Smoothly level off near 21.5 mm.
    """
    width = .001
    x = max(0., RELEASE_EDGE - distance)
    correction = x * x / (2 * width) if x < width else x - width / 2
    desired = distance + .75 * correction
    if desired >= RELEASE_FLOOR + width / 2:
        return desired
    remaining = max(0., desired - RELEASE_FLOOR + width / 2)
    return RELEASE_FLOOR + remaining**2 / (2 * width)


class _Task:
    """A local chart on one arm's redundant branch, anchored at refined IK."""

    def __init__(self, arm, seed, torso, target, q):
        self.arm, self.seed, self.torso, self.target = arm, seed, torso, target
        self.q = q
        self.step = float(np.max(np.abs(q - seed)))
        self.margin = arm._limit_margin(q)
        self.error = ik._error(ik._fk(arm, q, torso)[0], target)


    def alternatives(self, distance, before, anchor=None):
        """Linearize clearance along the null direction, then reproject onto the TCP."""
        q = self.q
        after = distance(q)
        gain = _gain(before, after, self.step)
        margin, error = self.margin, self.error
        max_adjustment = min(LOCAL_STEP, 4. * self.step)
        if anchor is not None:
            # Use the unconstrained branch only to set the desired clearance,
            # residual and minimum margin. Ease in and out with matching slopes.
            gain = _clearance_target(distance(anchor.q)) - after
            margin, error = anchor.margin, anchor.error
            max_adjustment = min(LOCAL_STEP, 2.5 * max(self.step, anchor.step))
        if abs(gain) <= 1e-10:
            return
        # Final corrections must keep the reference's minimum joint margin.
        radius = max(self.step, LOCAL_STEP)
        lo = np.minimum(np.maximum(self.arm.lower + margin, self.seed - radius), q)
        hi = np.maximum(np.minimum(self.arm.upper - margin, self.seed + radius), q)
        full = self.arm.neutral.copy()
        full[self.arm.torso_indices] = self.torso
        jac = self.arm._eval_pose_and_jac(
            q, full, self.target[:3, 3], self.target[:3, :3], True)[1]
        _, sigma, vt = np.linalg.svd(jac, full_matrices=True)
        if sigma[-1] <= 1e-7 * sigma[0]:
            return
        axis = vt[-1] / np.max(np.abs(vt[-1]))

        # Probe the actual minimum, including closest-pair changes. Never
        # evaluate outside the URDF range when probing a limiting joint.
        def probe(h):
            trial = q + h * axis
            if ik._in_limits(trial, self.arm.lower, self.arm.upper):
                return np.sign(gain) * (distance(trial) - after)
            return -np.inf

        h = 1e-5
        plus, minus = probe(h), probe(-h)
        slope = max(plus, minus) / h
        if slope <= 1e-6:
            return
        if minus > plus:
            axis = -axis
        moving = np.abs(axis) > 1e-10
        room = np.where(axis > 0, hi - q, q - lo)
        limit = min(max_adjustment, np.min(room[moving] / np.abs(axis[moving])))
        if limit < 1e-9:
            return
        # Leave room for the second-order correction back onto the TCP.
        length = min(.995 * limit, abs(gain) / slope)
        for scale in (1., .75, .5, .25):
            trial = q + scale * length * axis
            corrected = ik._refine(self.arm, trial, self.torso, self.target,
                                   lo, hi, polish=True)
            if (not ik._in_limits(corrected, lo, hi)
                    or self.arm._limit_margin(corrected) + 1e-12 < margin
                    or np.max(np.abs(corrected - q)) > max_adjustment + 1e-12):
                continue
            dp, dr = ik._error(ik._fk(self.arm, corrected, self.torso)[0], self.target)
            if (dp > max(error[0], 1e-9) or dr > max(error[1], 1e-9)
                    or np.sign(gain) * (distance(corrected) - after) <= 1e-10):
                continue
            yield corrected


class ActiveIK:
    """Reusable one-worker solver. No hidden trajectory or command state.

    The caller provides the last accepted seed on each frame. A rejected
    request has q=None, including when the current pose is already in the
    warning band. A recovery from such a pose needs a separate plan.
    """

    def __init__(self, *, checker=None):
        self.checker = CollisionChecker() if checker is None else checker
        self.arms = {side: TianxingArmIK(side, ik.URDF) for side in SIDES}
        self.single = {side: ArmChecker(side) for side in SIDES}
        if any(a.model_sha256 != self.checker.urdf_sha256 for a in self.arms.values()):
            raise ValueError("TY2 geometry and IK must use the same model")

    def _task(self, side, seed, torso, goal):
        arm = self.arms[side]
        q = ik.solve(arm, seed, torso, goal)
        if q is None or not ik._in_limits(q, arm.lower, arm.upper):
            return None
        task = _Task(arm, seed, torso, goal, q)
        if (task.step > ik.SMALL_JOINT or task.error[0] > ik.POS_TOL
                or task.error[1] > ik.ROT_TOL or task.margin < 0):
            return None
        return task

    def _torso_options(self, task, anchor=None):
        checker = self.single[task.arm.side]

        def distance(q):
            return checker.check(q, task.torso).distance_m

        if anchor is None:
            if distance(task.q) < OUTER:
                yield from task.alternatives(distance, distance(task.seed))
        elif task.step > 1e-9:
            if (distance(anchor.q) >= RELEASE_EDGE
                    and np.max(np.abs(anchor.q - task.q)) <= min(LOCAL_STEP, 2.5 * task.step)
                    and np.max(np.abs(anchor.q - task.seed)) <= max(LOCAL_STEP, task.step)):
                if anchor.q is not task.q:
                    yield anchor.q
            else:
                yield from task.alternatives(distance, distance(task.seed), anchor)
        yield task.q

    def solve_arm(self, side, seed7, torso4, target):
        """Single-arm torso analysis only. Cannot check the missing arm."""
        try:
            checker = self.single[side]
            seed, torso, goal = (np.asarray(x, dtype=float) for x in (seed7, torso4, target))
            if checker.check(seed, torso).distance_m <= HARD:
                return Result(None, "start_arm_torso")
            task = self._task(side, seed, torso, goal)
            if task is None:
                return Result(None, "ik_rejected")
            for q in self._torso_options(task):
                verdict = review_arm_segment(checker, seed, q, torso, clearance_m=HARD)
                if verdict.accepted:
                    return Result(q.copy(), "clear", q is not task.q)
            return Result(None, verdict.reason)
        except (KeyError, ValueError, TypeError, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
            return Result(None, "invalid")

    def _anchors(self, tasks, seed):
        return (None, None)

    def _pair_options(self, tasks, anchors, torso, start_gap):
        # Try shorter corrections lazily when the two arms interact.
        choices = ((left, right) for left in self._torso_options(tasks[0], anchors[0])
                   for right in self._torso_options(tasks[1], anchors[1]))
        for parts in choices:
            q = np.concatenate(parts)
            corrected = any(x is not task.q for x, task in zip(parts, tasks))
            gap = self.checker.check(q, torso).arm_arm.distance_m
            if gap < OUTER and gap < start_gap:
                # Try the redundant direction of either moving arm. A fixed
                # TCP-to-palm collision cannot be solved by elbow motion.
                alternatives = []
                for i, task in enumerate(tasks):
                    if parts[i] is not task.q:
                        continue
                    slot = slice(7 * i, 7 * (i + 1))

                    def distance(x):
                        pair = q.copy()
                        pair[slot] = x
                        return self.checker.check(pair, torso).arm_arm.distance_m

                    for x in task.alternatives(distance, start_gap):
                        trial = q.copy()
                        trial[slot] = x
                        alternatives.append((distance(x), trial))
                for _, trial in sorted(alternatives, key=lambda entry: -entry[0]):
                    yield trial, True
            yield q, corrected

    def solve_pair(self, seed14, torso4, goals, *, measured=None):
        """Return an atomic pair after reviewing the nominal and measured paths."""
        try:
            seed, torso, goals = (np.asarray(v, dtype=float) for v in (seed14, torso4, goals))
            if goals.shape != (2, 4, 4):
                return Result(None, "invalid")
            actual = seed if measured is None else np.asarray(measured, dtype=float)
            origins = [seed] if np.array_equal(actual, seed) else [seed, actual]
            for origin in origins:
                start = self.checker.check(origin, torso)
                if start.arm_arm.distance_m <= HARD:
                    return Result(None, "start_arm_arm")
                if start.arm_torso.distance_m <= HARD:
                    return Result(None, "start_arm_torso")
            tasks = [self._task(side, q, torso, goal) for side, q, goal in
                     zip(SIDES, np.split(seed, 2), goals)]
            if any(task is None for task in tasks):
                return Result(None, "ik_rejected")
            gap = self.checker.check(seed, torso).arm_arm.distance_m
            anchors = self._anchors(tasks, seed)
            reason = "margin_rejected"
            for pair, adjusted in self._pair_options(tasks, anchors, torso, gap):
                if any(a is not None and a.arm._limit_margin(x) + 1e-12 < a.margin
                       for a, x in zip(anchors, np.split(pair, 2))):
                    continue
                if np.max(np.abs(pair - actual)) > ik.SMALL_JOINT:
                    reason = "measured_step"
                    continue
                for origin in origins:
                    verdict = review_segment(self.checker, origin, pair, torso, clearance_m=HARD)
                    if not verdict.accepted:
                        reason = verdict.reason
                        break
                else:
                    return Result(pair, "clear", adjusted)
            return Result(None, reason)
        except (ValueError, TypeError, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
            return Result(None, "invalid")


class ActiveTrajectory(ActiveIK):
    """One two-arm trajectory, with a parallel numerical posture reference.

    Follow the same TCP requests on the unmodified IK branch to undo null
    motion on retreat. This reference is never sent to a controller. It is
    discarded whenever the next seed differs from the last accepted pair.
    """

    def __init__(self, *, checker=None):
        super().__init__(checker=checker)
        self.reset()

    def reset(self):
        self._last = self._reference = self._next = None

    def solve_pair(self, seed14, torso4, goals, *, measured=None):
        if self._last is not None:
            try:
                if not np.array_equal(self._last, np.asarray(seed14, dtype=float)):
                    self.reset()
            except (ValueError, TypeError, OverflowError):
                self.reset()
        self._next = None
        result = super().solve_pair(seed14, torso4, goals, measured=measured)
        if result.q is not None:
            self._last, self._reference = result.q.copy(), self._next
        return result

    def _anchors(self, tasks, seed):
        anchors = tasks
        if self._reference is not None and not np.array_equal(self._reference, seed):
            anchors = [task if np.array_equal(x, task.seed) else
                       self._task(task.arm.side, x, task.torso, task.target)
                       for x, task in zip(np.split(self._reference, 2), tasks)]
            if any(a is None for a in anchors):
                anchors = tasks
        self._next = np.concatenate([anchor.q for anchor in anchors])
        return anchors
