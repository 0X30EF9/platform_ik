"""Differential inverse kinematics for the fixed-base Leju dual-arm model."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin


Vector = tuple[float, float, float]
_ANGULAR_WEIGHT_M = 0.25
_MAX_RELATIVE_TWIST_ERROR = 0.02


@dataclass(frozen=True)
class Twist:
    """TCP velocity at the TCP origin, resolved in base or tool axes."""

    linear_m_s: Vector = (0.0, 0.0, 0.0)
    angular_rad_s: Vector = (0.0, 0.0, 0.0)
    frame: str = "base"


@dataclass(frozen=True)
class VelocityResult:
    success: bool
    joint_velocities_rad_s: dict[str, float]
    scale: float
    message: str


@dataclass(frozen=True)
class StraightLine:
    """Reference captured by start_line, expressed in base axes."""

    side: str
    origin: Vector
    direction: Vector
    orientation: tuple[Vector, Vector, Vector]


def _vector(value, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain three finite components")
    return vector


class LJArmVelocityIK:
    """Map measured joint positions and desired TCP twists to arm velocities."""

    def __init__(self, urdf_path=None, *, joint_velocity_scale=0.05, horizon_s=0.1):
        if not 0.0 < joint_velocity_scale <= 1.0 or not math.isfinite(horizon_s) or horizon_s <= 0:
            raise ValueError("joint_velocity_scale must be in (0, 1] and horizon_s must be positive")
        self._velocity_scale = joint_velocity_scale
        self._horizon_s = horizon_s
        default_urdf = Path(__file__).with_name("urdf") / "biped_s45.urdf"
        path = default_urdf if urdf_path is None else Path(urdf_path)
        joints = ET.parse(path).getroot().findall("joint")
        if any(joint.get("type") not in {"fixed", "revolute", "prismatic"}
               or joint.find("mimic") is not None for joint in joints):
            raise ValueError("the URDF must use a fixed base and bounded independent scalar joints")

        self._model = pin.buildModelFromUrdf(str(path))
        model = self._model
        self._base_id = self._body_frame_id("base_link")
        if model.frames[self._base_id].parentJoint != 0:
            raise ValueError("base_link must be fixed to the model origin")
        names = tuple(model.names)[1:]
        if len(names) != model.nq or model.nq != model.nv:
            raise ValueError("each movable joint must have one position and one velocity coordinate")
        self._joint_ids = {name: index for index, name in enumerate(names, start=1)}
        self.required_joint_names = tuple(sorted(names, key=lambda name: model.joints[self._joint_ids[name]].idx_q))
        self._lower = np.asarray(model.lowerPositionLimit).copy()
        self._upper = np.asarray(model.upperPositionLimit).copy()
        if not np.isfinite(self._lower).all() or not np.isfinite(self._upper).all() or np.any(self._lower > self._upper):
            raise ValueError("invalid position limits in URDF")

        revolute = {joint.get("name") for joint in joints if joint.get("type") == "revolute"}
        self._arm_names = {}
        self._tcp_ids = {}
        for side, prefix in (("left", "l"), ("right", "r")):
            names = tuple(f"zarm_{prefix}{number}_joint" for number in range(1, 8))
            if not set(names) <= revolute or not set(names) <= self._joint_ids.keys():
                raise ValueError(f"the URDF is missing the seven revolute joints of the {side} arm")
            self._arm_names[side] = names
            self._tcp_ids[side] = self._body_frame_id(f"zarm_{prefix}7_end_effector")
        caps = np.asarray(model.velocityLimit)
        for names in self._arm_names.values():
            indices = [model.joints[self._joint_ids[name]].idx_v for name in names]
            if not np.isfinite(caps[indices]).all() or np.any(caps[indices] <= 0.0):
                raise ValueError("arm joints need positive finite URDF velocity limits")

    def _body_frame_id(self, name):
        frame_id = self._model.getFrameId(name, pin.FrameType.BODY)
        if frame_id >= self._model.nframes:
            raise ValueError(f"the URDF is missing the link {name}")
        return frame_id

    def _configuration(self, positions: Mapping[str, float]):
        if not isinstance(positions, Mapping):
            raise ValueError("positions must map joint names to measured positions")
        try:
            q = np.asarray([positions[name] for name in self.required_joint_names], dtype=float)
        except KeyError as error:
            raise ValueError(f"missing measured joint position for {error.args[0]}") from error
        if q.shape != self._lower.shape or not np.isfinite(q).all():
            raise ValueError("each measured joint needs a finite scalar position")
        if np.any(q < self._lower) or np.any(q > self._upper):
            raise ValueError("measured joint position outside the URDF limits")
        return q

    def _tcp_in_base(self, positions, side):
        if side not in self._tcp_ids:
            raise ValueError("side must be left or right")
        q = self._configuration(positions)
        data = self._model.createData()
        pin.framesForwardKinematics(self._model, data, q)
        return data.oMf[self._base_id].inverse() * data.oMf[self._tcp_ids[side]]

    def solve_velocity(self, positions: Mapping[str, float], *, left: Twist | None = None,
                       right: Twist | None = None) -> VelocityResult:
        """Solve one or both arm twists with all other joints held at measured positions."""
        q = self._configuration(positions)
        commands = [(side, twist) for side, twist in (("left", left), ("right", right)) if twist is not None]
        if not commands:
            raise ValueError("supply a left or right twist")
        names = tuple(name for side, _ in commands for name in self._arm_names[side])
        zero_velocities = dict.fromkeys(names, 0.0)
        desired = []
        for _, twist in commands:
            if not isinstance(twist, Twist) or twist.frame not in ("base", "tool"):
                raise ValueError("each command must be a Twist in base or tool axes")
            desired.extend((_vector(twist.linear_m_s, "linear_m_s"),
                            _ANGULAR_WEIGHT_M * _vector(twist.angular_rad_s, "angular_rad_s")))
        target = np.concatenate(desired)
        magnitude = float(np.max(np.abs(target)))
        if magnitude == 0.0:
            return VelocityResult(True, zero_velocities, 1.0, "zero twist")

        model = self._model
        active = [model.joints[self._joint_ids[name]] for name in names]
        q_indices = [joint.idx_q for joint in active]
        v_indices = [joint.idx_v for joint in active]
        data = model.createData()
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)
        rows = []
        for side, twist in commands:
            tcp_id = self._tcp_ids[side]
            axes_id = self._base_id if twist.frame == "base" else tcp_id
            axes_from_world = data.oMf[axes_id].rotation.T
            jacobian = np.asarray(pin.getFrameJacobian(model, data, tcp_id, pin.LOCAL_WORLD_ALIGNED))
            rows.extend((axes_from_world @ jacobian[:3, v_indices],
                         _ANGULAR_WEIGHT_M * (axes_from_world @ jacobian[3:, v_indices])))
        jacobian = np.vstack(rows)
        if not np.isfinite(jacobian).all():
            return VelocityResult(False, zero_velocities, 0.0, "nonfinite Jacobian")

        target /= magnitude
        damping = 1e-4 * max(1.0, np.linalg.norm(jacobian))
        system = jacobian @ jacobian.T + damping**2 * np.eye(len(target))
        try:
            velocity = jacobian.T @ np.linalg.solve(system, target)
        except np.linalg.LinAlgError:
            return VelocityResult(False, zero_velocities, 0.0, "velocity IK solve failed")
        achieved = (jacobian @ velocity).reshape(-1, 6)
        requested = target.reshape(-1, 6)
        errors = np.linalg.norm(achieved - requested, axis=1)
        allowed = _MAX_RELATIVE_TWIST_ERROR * np.linalg.norm(requested, axis=1) + 1e-12
        if not np.isfinite(errors).all() or np.any(errors > allowed):
            return VelocityResult(False, zero_velocities, 0.0, "requested twist cannot be followed")

        # The same scale is applied to both arms, preserving task directions and timing.
        distance = np.where(velocity >= 0, self._upper[q_indices] - q[q_indices],
                            q[q_indices] - self._lower[q_indices])
        cap = np.minimum(model.velocityLimit[v_indices] * self._velocity_scale, distance / self._horizon_s)
        moving = velocity != 0.0
        with np.errstate(over="ignore", divide="ignore"):
            scale = min(magnitude, float(np.min(cap[moving] / np.abs(velocity[moving]), initial=np.inf)))
        limited = scale < magnitude
        return VelocityResult(True, dict(zip(names, (velocity * scale).tolist())), scale / magnitude,
                              "joint limits scaled the twist" if limited else "twist followed")

    def start_line(self, positions: Mapping[str, float], side: str, direction: Vector,
                   *, frame="base") -> StraightLine:
        """Capture a line passing through the measured TCP and its initial orientation."""
        direction = _vector(direction, "direction")
        magnitude = float(np.max(np.abs(direction)))
        if magnitude == 0.0 or frame not in ("base", "tool"):
            raise ValueError("line needs a nonzero direction in base or tool axes")
        direction = direction / magnitude
        direction /= np.linalg.norm(direction)
        pose = self._tcp_in_base(positions, side)
        if frame == "tool":
            direction = pose.rotation @ direction
        return StraightLine(side, tuple(pose.translation), tuple(direction),
                            tuple(tuple(row) for row in pose.rotation))

    def line_twist(self, positions: Mapping[str, float], line: StraightLine, speed_m_s: float) -> Twist:
        """Generate a base-frame twist with lateral and orientation feedback."""
        if not math.isfinite(speed_m_s) or speed_m_s < 0.0:
            raise ValueError("line speed must be finite and nonnegative")
        pose = self._tcp_in_base(positions, line.side)
        if speed_m_s == 0.0:
            return Twist()
        direction = np.asarray(line.direction)
        displacement = pose.translation - line.origin
        lateral = displacement - direction * np.dot(direction, displacement)
        correction = -4.0 * lateral
        correction_norm = np.linalg.norm(correction)
        if correction_norm > 0.25 * speed_m_s:
            correction *= (0.25 * speed_m_s) / correction_norm
        angular = 4.0 * pin.log3(np.asarray(line.orientation) @ pose.rotation.T)
        angular_norm = np.linalg.norm(angular)
        if angular_norm > 0.5:
            angular *= 0.5 / angular_norm
        return Twist(tuple(speed_m_s * direction + correction), tuple(angular))
