"""Offline TY2 signed clearances for two arms and the yawing upper torso.

Capsules approximate the illustrative shells in sim.py. They are uncalibrated,
may over- or underestimate clearance, and omit fingers, tools, payloads, head,
lower body, same-arm pairs and the environment. Distances apply at one pose.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pinocchio as pin
import coal

from .tianxing_ik import ARM_JOINTS, TORSO_JOINTS

_URDF = Path(__file__).with_name("tianxing.urdf")
_JOINTS = (*ARM_JOINTS["left"], *ARM_JOINTS["right"], *TORSO_JOINTS)
_ZERO = (0., 0., 0.)


@dataclass(frozen=True)
class Clearance:
    """Minimum signed surface distance in metres. Negative means overlap."""
    distance_m: float
    links: tuple[str, str]
    geometries: tuple[str, str]


@dataclass(frozen=True)
class CollisionReport:
    arm_arm: Clearance
    arm_torso: Clearance


@dataclass(frozen=True)
class _Capsule:
    link: str
    part: str
    radius: float
    start: tuple
    end: tuple

    @property
    def name(self):
        return f"{self.link}/{self.part}"

    def geometry(self, model):
        frame_id = model.getFrameId(self.link)
        frame = model.frames[frame_id]
        a, b = np.asarray(self.start), np.asarray(self.end)
        # Coal's capsule lies on local Z. Its length excludes both end caps.
        rotation = pin.Quaternion.FromTwoVectors(np.array([0., 0., 1.]), b - a)
        local = pin.SE3(rotation.matrix(), (a + b) / 2)
        shape = coal.Capsule(self.radius, np.linalg.norm(b - a))
        # Fixed TCP frames have a nonidentity transform from the wrist joint.
        return pin.GeometryObject(self.name, frame.parentJoint, frame_id,
                                  frame.placement * local, shape)


def _arm(side):
    sign = 1 if side == "left" else -1
    pitch, roll, yaw, elbow, forearm, wrist, flange = (
        name.removesuffix("_joint") + "_link" for name in ARM_JOINTS[side])
    # Local segment axes follow the joint offsets in tianxing.urdf, in metres.
    # A 45 mm radius around TCP-to-palm is an estimate. The URDF has no hand.
    palm_z = -.0711 if side == "left" else -.0708
    return (
        _Capsule(pitch, "mount", .064, _ZERO, (0., sign*.068, 0.)),
        _Capsule(roll, "socket", .053, _ZERO, (0., 0., -.1025)),
        _Capsule(yaw, "upper", .050, _ZERO, (0., 0., -.14)),
        _Capsule(yaw, "distal", .042, (0., 0., -.14), (.02, 0., -.1975)),
        _Capsule(elbow, "hinge", .049, (0., -.015, 0.), (0., .015, 0.)),
        _Capsule(elbow, "shaft", .038, _ZERO, (-.02, 0., -.0543)),
        _Capsule(forearm, "forearm", .043, _ZERO, (0., sign*.002, -.1887)),
        _Capsule(wrist, "wrist", .032, _ZERO, (.000050485, 0., -.02)),
        _Capsule(flange, "roller", .034, (-.018, 0., 0.), (.018, 0., 0.)),
        _Capsule(flange, "flange", .032, _ZERO, (0., 0., -.084799)),
        _Capsule(f"{side}_tcp_link", "palm", .045, _ZERO, (0., 0., palm_z)),
    )


_TORSO = (
    _Capsule("waist_yaw_link", "waist", .098, (0., 0., .06), (0., 0., .20)),
    _Capsule("waist_yaw_link", "chest", .119, (0., -.026, .303), (0., .026, .303)),
    _Capsule("waist_yaw_link", "shoulders", .106, (0., -.063, .367), (0., .063, .367)),
    _Capsule("waist_yaw_link", "neck", .052, (0., 0., .46), (0., 0., .52)),
)


class _Group:
    """One native batch per category so each has its own signed minimum."""

    def __init__(self, model, first, second):
        self.geometry = pin.GeometryModel()
        ids = {c: self.geometry.addGeometryObject(c.geometry(model)) for c in first + second}
        pairs = tuple(product(first, second))
        for a, b in pairs:
            self.geometry.addCollisionPair(pin.CollisionPair(ids[a], ids[b]))
        self.names = tuple((a.name, b.name) for a, b in pairs)
        self.links = tuple((a.link, b.link) for a, b in pairs)
        self.data = self.geometry.createData()
        for request in self.data.distanceRequests:
            request.enable_signed_distance = True

    def nearest(self, model, data):
        pin.updateGeometryPlacements(model, data, self.geometry, self.data)
        i = pin.computeDistances(self.geometry, self.data)
        d = float(self.data.distanceResults[i].min_distance)
        if not np.isfinite(d):
            raise ArithmeticError("Non-finite TY2 collision distance")
        return Clearance(d, self.links[i], self.names[i])


def _reach_bounds(model, capsules):
    """Per-axis upper bound on displacement in m/rad, independent of pose.

    A point on a capsule's centre line moves at most the sum of downstream
    link lengths times the joint travel. The spherical dilation is constant.
    Include fixed frame offsets (notably the TCP). Recompute on model load.
    """
    lengths = {model.getJointId(name): 0. for name in _JOINTS[:14]}
    for capsule in capsules:
        frame = model.frames[model.getFrameId(capsule.link)]
        joint = frame.parentJoint
        radius = max(np.linalg.norm(frame.placement.act(np.asarray(point)))
                     for point in (capsule.start, capsule.end))
        while joint in lengths:
            lengths[joint] = max(lengths[joint], radius)
            radius += np.linalg.norm(model.jointPlacements[joint].translation)
            joint = model.parents[joint]
        if joint != model.getJointId("waist_yaw_joint"):
            raise ValueError("Unexpected TY2 upper-body chain")
    return tuple(float(value) for value in lengths.values())


def _moving(capsules):
    # The shoulder mount and socket intentionally overlap the chest.
    # Start torso checks at shoulder yaw, 102.5 mm down from the roll axis.
    return tuple(c for c in capsules if c.part not in ("mount", "socket"))


class _Checker:
    """Shared input validation and mutable FK state. One instance per worker."""

    version = "ty2-upper-capsules-v1"

    def __init__(self, names):
        self._names = names
        self.urdf_sha256 = sha256(_URDF.read_bytes()).hexdigest()
        self._model = model = pin.buildModelFromUrdf(str(_URDF))
        self._data = model.createData()
        self._q = pin.neutral(model)
        self._indices = np.array([model.joints[model.getJointId(n)].idx_q for n in names])
        self._lo = model.lowerPositionLimit[self._indices]
        self._hi = model.upperPositionLimit[self._indices]

    def _forward(self, arms, torso4):
        n = len(self._names) - 4
        arms = np.asarray(arms, dtype=float)
        torso = np.zeros(4) if torso4 is None else np.asarray(torso4, dtype=float)
        if arms.shape != (n,) or torso.shape != (4,):
            raise ValueError(f"Expected q{n} shape ({n},) and torso4 shape (4,)")
        values = np.concatenate((arms, torso))
        invalid = ~np.isfinite(values) | (values < self._lo) | (values > self._hi)
        if invalid.any():
            names = ", ".join(self._names[i] for i in np.flatnonzero(invalid))
            raise ValueError(f"Non-finite or outside URDF limits (rad): {names}")
        self._q[self._indices] = values
        pin.forwardKinematics(self._model, self._data, self._q)


class ArmChecker(_Checker):
    """One arm against the upper torso. No opposite-arm geometry or clearance."""

    def __init__(self, side):
        if side not in ARM_JOINTS:
            raise ValueError("side must be left or right")
        super().__init__((*ARM_JOINTS[side], *TORSO_JOINTS))
        self.side = side
        moving = _moving(_arm(side))
        self._body = _Group(self._model, moving, _TORSO)
        self.pairs = self._body.names
        # Native result references update in place on each call to computeDistances.
        self._results = tuple(self._body.data.distanceResults)
        axes = slice(0, 7) if side == "left" else slice(7, 14)
        reach = np.array([_reach_bounds(self._model, (c,))[axes] for c in moving])
        self._reach = reach.repeat(len(_TORSO), axis=0)
        self._radius = np.array([a.radius + b.radius for a, b in product(moving, _TORSO)])

    def check(self, q7, torso4=None) -> Clearance:
        """Return the closest arm/torso pair at seven joint angles in radians."""
        self._forward(q7, torso4)
        return self._body.nearest(self._model, self._data)

    def _distances(self):
        """Copy the complete pair profile from the most recent check."""
        return np.array([r.min_distance for r in self._results])


class CollisionChecker(_Checker):
    """Reusable offline checker. Use one instance per worker (mutable FK data)."""

    def __init__(self):
        super().__init__(_JOINTS)
        model = self._model
        left, right = _arm("left"), _arm("right")
        self.travel_bounds = _reach_bounds(model, left + right)
        self._arms = _Group(model, left, right)
        self._body = _Group(model, _moving(left + right), _TORSO)
        self.pairs = {"arm_arm": self._arms.names, "arm_torso": self._body.names}

    def check(self, q14, torso4=None) -> CollisionReport:
        """Check left 7, right 7, and optional leg1, leg2, waist pitch, yaw (rad).

        All tested shapes descend from waist_yaw_link. Absent torso feedback
        therefore leaves these relative distances invariant. No conclusion
        about clearances to other parts of the body follows.
        """
        self._forward(q14, torso4)
        return CollisionReport(self._arms.nearest(self._model, self._data),
                               self._body.nearest(self._model, self._data))
