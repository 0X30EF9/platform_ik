"""Offline review of joint-linear arm paths. Never issues a command."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .collision import ArmChecker, Clearance, CollisionChecker, CollisionReport


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reason: str
    checks: int
    # Worst sampled clearance, not an estimate of the continuous minimum.
    worst: CollisionReport | None
    fraction: float | None
    sampled_minima: CollisionReport | None


@dataclass(frozen=True)
class ArmDecision:
    accepted: bool
    reason: str
    checks: int
    worst: Clearance | None
    fraction: float | None


def _validate(clearance_m, max_checks):
    if (not np.isfinite(clearance_m) or clearance_m < 0 or type(max_checks) is not int
            or max_checks < 2):
        raise ValueError("Expected nonnegative finite clearance and at least two checks")


def _arm_loss(checker, delta, clearance_m):
    """Bound between-sample clearance loss per pair for unit parameter width.

    Each centre-line point is a sum of rotated link offsets. For an offset
    of length l, the speed and acceleration are at most l*S and l*S² where
    S sums absolute upstream joint rates. The reach columns are suffix sums
    of l, hence the difference of successive S² values below.

    For any fixed torso point, squared distance to the moving point's chord
    is >= D² - (h*speed)²/4, with D the smaller endpoint centre distance.
    Thus distance drops by at most (h*speed)²/(4*D). The true point departs
    from its chord by <= acceleration*h²/8. Both endpoints passed, so D is
    at least the radii plus clearance. This holds for every point pair,
    even when the nearest points change. h is the interval width in [0, 1].
    """
    rates = np.abs(delta)
    speed = checker._reach @ rates
    acceleration = checker._reach @ (rates * (2 * np.cumsum(rates) - rates))
    return speed**2 / (4 * (checker._radius + clearance_m)) + acceleration / 8


def review_arm_segment(checker: ArmChecker, start, end, torso4=None, *,
                       clearance_m=.020, max_checks=256) -> ArmDecision:
    """Check one arm against the torso, without assuming a pose for the other."""
    _validate(clearance_m, max_checks)
    checks, worst, where = 0, None, None

    def decision(reason):
        return ArmDecision(reason == "clear", reason, checks, worst, where)

    def sample(q, t):
        nonlocal checks, worst, where
        checks += 1
        hit = checker.check(q, torso4)
        if not np.isfinite(hit.distance_m):
            raise ArithmeticError("Invalid clearance")
        if worst is None or hit.distance_m < worst.distance_m:
            worst, where = hit, t
        if hit.distance_m <= clearance_m:
            return None
        distances = checker._distances()
        if not np.isfinite(distances).all() or distances.min() != hit.distance_m:
            raise ArithmeticError("Invalid arm/torso distance profile")
        return distances

    def rejection():
        return decision("arm_torso_overlap" if worst.distance_m <= 0 else "arm_torso_margin")

    try:
        a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        da = sample(a, 0.)
        if da is None:
            return rejection()
        if np.array_equal(a, b):
            return decision("clear")
        db = sample(b, 1.)
        if db is None:
            return rejection()
        delta = b - a
        loss = _arm_loss(checker, delta, clearance_m)
        intervals = deque([(0., 1., da, db)])
        while intervals:
            lo, hi, first, last = intervals.popleft()
            if np.all(np.minimum(first, last) > clearance_m + loss * (hi - lo)**2 + 1e-11):
                continue
            mid = (lo + hi) / 2
            if checks >= max_checks or not lo < mid < hi:
                return decision("unresolved")
            dm = sample(a + mid * delta, mid)
            if dm is None:
                return rejection()
            intervals.extend(((lo, mid, first, dm), (mid, hi, dm, last)))
        return decision("clear")
    except (ValueError, TypeError, ArithmeticError, RuntimeError):
        return decision("invalid")


def review_segment(checker: CollisionChecker, start, end, torso4=None, *,
                   clearance_m=.020, max_checks=256) -> Decision:
    """Require clearance for both categories throughout the modelled segment.

    At each interval, every point is at most half an interval from a sampled
    endpoint. Each moving capsule's displacement is bounded by summing
    absolute joint travel times reach. Distances between arms can decrease
    by the sum of both bounds, distances to the common torso by their max.
    Bisect unless BOTH endpoint minima cover that loss. Fail closed when
    the budget runs out. The margin is illustrative, not a hardware limit.
    """
    _validate(clearance_m, max_checks)
    checks, worst, where, nearest = 0, None, None, np.inf
    minima = None

    def decision(reason):
        return Decision(reason == "clear", reason, checks, worst, where, minima)

    def sample(q, t):
        nonlocal checks, worst, where, nearest, minima
        checks += 1
        report = checker.check(q, torso4)
        d = (report.arm_arm.distance_m, report.arm_torso.distance_m)
        if not np.isfinite(d).all():
            raise ArithmeticError("Invalid clearance")
        if minima is None:
            minima = report
        else:
            minima = CollisionReport(
                report.arm_arm if d[0] < minima.arm_arm.distance_m else minima.arm_arm,
                report.arm_torso if d[1] < minima.arm_torso.distance_m else minima.arm_torso)
        if min(d) < nearest:
            worst, where, nearest = report, t, min(d)
        return d

    def rejection():
        group = "arm_arm" if worst.arm_arm.distance_m <= worst.arm_torso.distance_m else "arm_torso"
        return decision(group + ("_overlap" if nearest <= 0 else "_margin"))

    try:
        a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        da = sample(a, 0.)
        if nearest <= clearance_m:
            return rejection()
        if np.array_equal(a, b):
            return decision("clear")
        db = sample(b, 1.)
        if nearest <= clearance_m:
            return rejection()
        delta = b - a
        left, right = (np.abs(delta) * checker.travel_bounds).reshape(2, 7).sum(axis=1)
        intervals = deque([(0., 1., da, db)])
        while intervals:
            lo, hi, first, last = intervals.popleft()
            half = (hi - lo) / 2
            if (min(first[0], last[0]) > clearance_m + half * (left + right)
                    and min(first[1], last[1]) > clearance_m + half * max(left, right)):
                continue
            mid = lo + half
            if checks >= max_checks or not lo < mid < hi:
                return decision("unresolved")
            dm = sample(a + mid * delta, mid)
            if nearest <= clearance_m:
                return rejection()
            intervals.extend(((lo, mid, first, dm), (mid, hi, dm, last)))
        return decision("clear")
    except (ValueError, TypeError, ArithmeticError, RuntimeError):
        return decision("invalid")
