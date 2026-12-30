"""Shared geometric types, task commands, and structured solver results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pinocchio as pin


Vector = tuple[float, float, float]


def validate_vector3(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    """Validate and convert a 3D vector to a finite float64 numpy array."""
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain three finite components")
    return vector


def validate_task_weights(
    value: Sequence[float] | np.ndarray,
    name: str = "task_weights",
) -> tuple[float, float, float, float, float, float]:
    """Validate a 6D task-axis weight vector [wx, wy, wz, wrx, wry, wrz]."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
        raise ValueError(f"{name} must be a sequence of six finite non-negative numbers")
    items = list(value)
    if len(items) != 6 or any(isinstance(x, bool) for x in items):
        raise ValueError(f"{name} must contain six finite non-negative numbers")
    arr = np.asarray(items, dtype=float)
    if arr.shape != (6,) or not np.isfinite(arr).all() or np.any(arr < 0.0):
        raise ValueError(f"{name} must contain six finite non-negative numbers")
    if not np.any(arr > 0.0):
        raise ValueError(f"{name} must have at least one positive weight")
    return tuple(float(x) for x in arr)


def normalize_quaternion(quat: Sequence[float] | np.ndarray, name: str = "quat") -> np.ndarray:
    """Validate and normalize an [x, y, z, w] quaternion."""
    q = np.asarray(quat, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError(f"{name} must contain four finite components [qx, qy, qz, qw]")
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        raise ValueError(f"{name} must have non-zero norm")
    return q / norm


def quat_to_rot_matrix(quat: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert an [x, y, z, w] quaternion (auto-normalized) to a 3x3 SO(3) matrix."""
    qx, qy, qz, qw = normalize_quaternion(quat)
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=float,
    )


def rot_matrix_to_quat(rotation: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to an [x, y, z, w] unit quaternion."""
    rot = np.asarray(rotation, dtype=float)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError("rotation must be a finite 3x3 matrix")
    q = pin.Quaternion(rot)
    q.normalize()
    return np.array([q.x, q.y, q.z, q.w], dtype=float)


def euler_to_homomat(
    roll: float,
    pitch: float,
    yaw: float,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    degrees: bool = True,
) -> np.ndarray:
    """Convert ROS-standard extrinsic RPY (X->Y->Z, i.e. Rz @ Ry @ Rx) + translation to 4x4 matrix."""
    if degrees:
        roll = math.radians(roll)
        pitch = math.radians(pitch)
        yaw = math.radians(yaw)

    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)

    homomat = np.eye(4, dtype=float)
    homomat[:3, :3] = rz @ ry @ rx
    homomat[:3, 3] = [float(x), float(y), float(z)]
    return homomat


def euler_to_quaternion(
    roll: float,
    pitch: float,
    yaw: float,
    degrees: bool = True,
) -> np.ndarray:
    """Convert ROS-standard extrinsic RPY (X->Y->Z) to a unit [qx, qy, qz, qw] quaternion."""
    if degrees:
        roll = math.radians(roll)
        pitch = math.radians(pitch)
        yaw = math.radians(yaw)

    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return normalize_quaternion(np.array([qx, qy, qz, qw], dtype=float))


def _project_so3(rotation: np.ndarray, tol: float = 1e-3) -> np.ndarray:
    """Validate that a 3x3 matrix is close to SO(3) and project onto exact SO(3)."""
    rot = np.asarray(rotation, dtype=float)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError("rotation must be a finite 3x3 matrix")
    err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
    det = float(np.linalg.det(rot))
    if err > tol or abs(det - 1.0) > tol:
        raise ValueError(
            f"rotation matrix is not a valid SO(3) matrix (orthogonality_err={err:.4g}, det={det:.4g})"
        )
    if err > 1e-12:
        u, _, vt = np.linalg.svd(rot)
        rot = u @ vt
        if np.linalg.det(rot) < 0.0:
            u[:, -1] *= -1.0
            rot = u @ vt
    return rot


@dataclass(frozen=True)
class Pose:
    """Rigid 3D pose in SE(3) with validated translation and SO(3) rotation."""

    position: np.ndarray
    rotation: np.ndarray

    def __post_init__(self) -> None:
        pos = validate_vector3(self.position, "position").copy()
        rot = _project_so3(self.rotation).copy()
        pos.setflags(write=False)
        rot.setflags(write=False)
        object.__setattr__(self, "position", pos)
        object.__setattr__(self, "rotation", rot)

    @classmethod
    def identity(cls) -> Pose:
        return cls(np.zeros(3, dtype=float), np.eye(3, dtype=float))

    @classmethod
    def from_se3(cls, se3: pin.SE3) -> Pose:
        return cls(np.asarray(se3.translation, dtype=float), np.asarray(se3.rotation, dtype=float))

    @classmethod
    def from_matrix(cls, matrix: Sequence[Sequence[float]] | np.ndarray) -> Pose:
        mat = np.asarray(matrix, dtype=float)
        if mat.shape != (4, 4) or not np.isfinite(mat).all():
            raise ValueError("homogeneous transform must be a finite 4x4 matrix")
        if not np.allclose(mat[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-4):
            raise ValueError("last row of 4x4 homogeneous transform must be [0, 0, 0, 1]")
        return cls(mat[:3, 3], mat[:3, :3])

    @classmethod
    def from_pos_quat(
        cls,
        position: Sequence[float] | np.ndarray,
        quat: Sequence[float] | np.ndarray,
    ) -> Pose:
        return cls(validate_vector3(position, "position"), quat_to_rot_matrix(quat))

    @classmethod
    def from_rpy(
        cls,
        roll: float,
        pitch: float,
        yaw: float,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        degrees: bool = True,
    ) -> Pose:
        return cls.from_matrix(euler_to_homomat(roll, pitch, yaw, x=x, y=y, z=z, degrees=degrees))

    @classmethod
    def from_any(cls, value: Any) -> Pose:
        """Accept Pose, pin.SE3, 4x4 matrix, or {'pos': ..., 'quat': ...} mapping."""
        if isinstance(value, cls):
            return value
        if isinstance(value, pin.SE3):
            return cls.from_se3(value)
        if isinstance(value, Mapping):
            if "pos" in value and "quat" in value:
                return cls.from_pos_quat(value["pos"], value["quat"])
            if "position" in value and "rotation" in value:
                return cls(value["position"], value["rotation"])
            if "position" in value and "quat" in value:
                return cls.from_pos_quat(value["position"], value["quat"])
            raise ValueError(
                "pose dict must contain ('pos', 'quat'), ('position', 'quat'), or ('position', 'rotation')"
            )
        return cls.from_matrix(value)

    def to_se3(self) -> pin.SE3:
        return pin.SE3(self.rotation.copy(), self.position.copy())

    def to_matrix(self) -> np.ndarray:
        mat = np.eye(4, dtype=float)
        mat[:3, :3] = self.rotation
        mat[:3, 3] = self.position
        return mat

    def to_quat(self) -> np.ndarray:
        return rot_matrix_to_quat(self.rotation)


@dataclass(frozen=True)
class Twist:
    """TCP velocity at the TCP origin, resolved in base or tool axes."""

    linear_m_s: Vector = (0.0, 0.0, 0.0)
    angular_rad_s: Vector = (0.0, 0.0, 0.0)
    frame: str = "base"


@dataclass(frozen=True)
class VelocityResult:
    """Structured output of differential / velocity IK."""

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


@dataclass(frozen=True)
class IKCandidate:
    """Single verified joint-space candidate from multi-branch / nullspace IK."""

    q: np.ndarray
    joint_positions: dict[str, float]
    position_errors: dict[str, float]
    orientation_errors: dict[str, float]
    min_limit_margin: float
    max_joint_delta: float

    @property
    def max_position_error(self) -> float:
        return max(self.position_errors.values(), default=0.0)

    @property
    def max_orientation_error(self) -> float:
        return max(self.orientation_errors.values(), default=0.0)


@dataclass(frozen=True)
class IKResult:
    """Structured output of position IK with explicit convergence and error metrics."""

    success: bool
    q: np.ndarray
    joint_positions: dict[str, float]
    position_errors: dict[str, float]
    orientation_errors: dict[str, float]
    iterations: int
    solve_time_s: float
    message: str
    min_limit_margin: float = 0.0
    candidates: tuple[IKCandidate, ...] = ()

    @property
    def max_position_error(self) -> float:
        return max(self.position_errors.values(), default=0.0)

    @property
    def max_orientation_error(self) -> float:
        return max(self.orientation_errors.values(), default=0.0)
