"""Hardware-agnostic multi-control-mode adapter, joint mapping, and safety guard."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
import math
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pinocchio as pin

from .calibration.profile import CalibrationProfile
from .config import LineTrackingConfig, PositionIKConfig, RobotConfig, VelocityIKConfig
from .kinematics import RobotKinematics, base_yaw_residual_and_jac
from .position_ik import GeneralPositionIK
from .types import IKResult, Pose, Twist, VelocityResult
from .velocity_ik import GeneralVelocityIK

if TYPE_CHECKING:
    from .collision import CollisionModel
    from .motion import NaturalMotionConfig, NaturalMotionPlanner
    from .profiles import RobotProfile


_RAD_TO_DEG = 180.0 / math.pi
_M_TO_MM = 1000.0


class ControlMode(str, Enum):
    """Supported robot controller command interfaces."""

    POSITION = "position"
    VELOCITY = "velocity"
    DELTA_POSITION = "delta_position"
    TRAJECTORY = "trajectory"

    @classmethod
    def coerce(cls, value: ControlMode | str) -> ControlMode:
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls(value.strip().lower())
            except ValueError as err:
                valid = ", ".join(m.value for m in cls)
                raise ValueError(f"Unsupported control mode {value!r}; expected one of: {valid}") from err
        raise ValueError(f"ControlMode must be a ControlMode or str, got {type(value).__name__}")


def _validate_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return val


def _validate_nonnegative_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite number")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be non-negative and finite")
    return val


@dataclass(frozen=True)
class JointChannelSpec:
    """Mapping metadata for a single joint between URDF SI units and an external driver."""

    urdf_name: str
    driver_name: str
    motor_id: int | str | None = None
    sign: float = 1.0
    zero_offset: float = 0.0
    is_revolute: bool = True
    unit: str = "rad"

    def __post_init__(self) -> None:
        if not self.urdf_name or not self.driver_name:
            raise ValueError("urdf_name and driver_name must be non-empty")
        sign = float(self.sign)
        if sign not in (-1.0, 1.0):
            raise ValueError(f"sign for joint '{self.urdf_name}' must be +1 or -1, got {self.sign}")
        offset = float(self.zero_offset)
        if not math.isfinite(offset):
            raise ValueError(f"zero_offset for joint '{self.urdf_name}' must be finite")
        valid_units = ("rad", "deg") if self.is_revolute else ("m", "mm")
        if self.unit not in valid_units:
            raise ValueError(
                f"unit for joint '{self.urdf_name}' must be one of {valid_units}, got {self.unit!r}"
            )
        object.__setattr__(self, "sign", sign)
        object.__setattr__(self, "zero_offset", offset)

    @property
    def unit_scale(self) -> float:
        if self.unit == "deg":
            return _RAD_TO_DEG
        if self.unit == "mm":
            return _M_TO_MM
        return 1.0


@dataclass(frozen=True)
class RobotControlSpec:
    """Driver schema, joint mapping, safety limits, and servo gains for a robot.

    Unit conversion & sign convention for joint ``j``:
    - Position (URDF SI -> driver):
      ``q_driver = unit_scale * (sign * q_urdf + zero_offset)``
    - Position (driver -> URDF SI):
      ``q_urdf = sign * (q_driver / unit_scale - zero_offset)``
    - Velocity / Delta / Acceleration (URDF SI -> driver):
      ``x_driver = unit_scale * sign * x_urdf``
    - Velocity / Delta / Acceleration (driver -> URDF SI):
      ``x_urdf = sign * (x_driver / unit_scale)``

    ``angle_unit`` applies only to revolute/continuous joints; ``linear_unit``
    applies only to prismatic joints. ``zero_offset`` is always stored in URDF
    SI units (radians or meters).
    """

    default_mode: ControlMode = ControlMode.POSITION
    control_dt: float = 0.02
    angle_unit: str = "rad"
    linear_unit: str = "m"
    joint_order: tuple[str, ...] | None = None
    driver_names: Mapping[str, str] = field(default_factory=dict)
    motor_ids: Mapping[str, int | str] = field(default_factory=dict)
    joint_signs: Mapping[str, float] = field(default_factory=dict)
    joint_offsets: Mapping[str, float] = field(default_factory=dict)
    joint_groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    position_limits: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    max_joint_velocities: Mapping[str, float] = field(default_factory=dict)
    default_max_velocity_rad_s: float = 2.0
    default_max_linear_velocity_m_s: float = 0.5
    max_joint_accelerations: Mapping[str, float] = field(default_factory=dict)
    default_max_acceleration_rad_s2: float = 10.0
    default_max_linear_acceleration_m_s2: float = 2.0
    max_joint_jerks: Mapping[str, float] = field(default_factory=dict)
    default_max_jerk_rad_s3: float | None = None
    default_max_linear_jerk_m_s3: float | None = None
    max_step_rad: float | None = None
    max_step_m: float | None = None
    velocity_scale: float = 1.0
    servo_pos_gain: float = 4.0
    servo_ori_gain: float = 4.0
    max_linear_speed_m_s: float = 0.5
    max_angular_speed_rad_s: float = 1.5
    limit_tolerance: float = 1e-2

    def __post_init__(self) -> None:
        object.__setattr__(self, "default_mode", ControlMode.coerce(self.default_mode))
        object.__setattr__(self, "control_dt", _validate_positive_finite(self.control_dt, "control_dt"))
        if self.angle_unit not in ("rad", "deg"):
            raise ValueError(f"angle_unit must be 'rad' or 'deg', got {self.angle_unit!r}")
        if self.linear_unit not in ("m", "mm"):
            raise ValueError(f"linear_unit must be 'm' or 'mm', got {self.linear_unit!r}")

        if self.joint_order is not None:
            order = tuple(str(n) for n in self.joint_order)
            if not order or len(set(order)) != len(order):
                raise ValueError("joint_order must be non-empty and contain unique joint names")
            object.__setattr__(self, "joint_order", order)

        driver_names = {str(k): str(v) for k, v in self.driver_names.items()}
        if len(set(driver_names.values())) != len(driver_names):
            raise ValueError("driver_names values must be unique")
        object.__setattr__(self, "driver_names", driver_names)

        motor_ids: dict[str, int | str] = {}
        for k, v in self.motor_ids.items():
            if isinstance(v, bool) or not isinstance(v, (int, str)):
                raise ValueError(f"motor_id for '{k}' must be int or str")
            motor_ids[str(k)] = v
        if len(set(motor_ids.values())) != len(motor_ids):
            raise ValueError("motor_ids values must be unique")
        object.__setattr__(self, "motor_ids", motor_ids)

        signs: dict[str, float] = {}
        for k, v in self.joint_signs.items():
            sv = float(v)
            if sv not in (-1.0, 1.0):
                raise ValueError(f"joint_signs['{k}'] must be +1 or -1, got {v}")
            signs[str(k)] = sv
        object.__setattr__(self, "joint_signs", signs)

        offsets: dict[str, float] = {}
        for k, v in self.joint_offsets.items():
            ov = float(v)
            if not math.isfinite(ov):
                raise ValueError(f"joint_offsets['{k}'] must be finite")
            offsets[str(k)] = ov
        object.__setattr__(self, "joint_offsets", offsets)

        groups: dict[str, tuple[str, ...]] = {}
        for gname, members in self.joint_groups.items():
            gkey = str(gname)
            if not gkey:
                raise ValueError("joint_groups keys must be non-empty")
            gtuple = tuple(str(m) for m in members)
            if len(set(gtuple)) != len(gtuple):
                raise ValueError(f"joint_groups['{gkey}'] contains duplicate joints")
            groups[gkey] = gtuple
        object.__setattr__(self, "joint_groups", groups)

        pos_limits: dict[str, tuple[float, float]] = {}
        for k, bounds in self.position_limits.items():
            if len(bounds) != 2:
                raise ValueError(f"position_limits['{k}'] must be a (lower, upper) pair")
            lo, hi = float(bounds[0]), float(bounds[1])
            if math.isnan(lo) or math.isnan(hi) or lo > hi:
                raise ValueError(f"position_limits['{k}'] must satisfy lower <= upper")
            pos_limits[str(k)] = (lo, hi)
        object.__setattr__(self, "position_limits", pos_limits)

        object.__setattr__(
            self,
            "max_joint_velocities",
            {str(k): _validate_positive_finite(v, f"max_joint_velocities['{k}']") for k, v in self.max_joint_velocities.items()},
        )
        object.__setattr__(
            self,
            "default_max_velocity_rad_s",
            _validate_positive_finite(self.default_max_velocity_rad_s, "default_max_velocity_rad_s"),
        )
        object.__setattr__(
            self,
            "default_max_linear_velocity_m_s",
            _validate_positive_finite(self.default_max_linear_velocity_m_s, "default_max_linear_velocity_m_s"),
        )
        object.__setattr__(
            self,
            "max_joint_accelerations",
            {str(k): _validate_positive_finite(v, f"max_joint_accelerations['{k}']") for k, v in self.max_joint_accelerations.items()},
        )
        object.__setattr__(
            self,
            "default_max_acceleration_rad_s2",
            _validate_positive_finite(self.default_max_acceleration_rad_s2, "default_max_acceleration_rad_s2"),
        )
        object.__setattr__(
            self,
            "default_max_linear_acceleration_m_s2",
            _validate_positive_finite(self.default_max_linear_acceleration_m_s2, "default_max_linear_acceleration_m_s2"),
        )
        object.__setattr__(
            self,
            "max_joint_jerks",
            {str(k): _validate_positive_finite(v, f"max_joint_jerks['{k}']") for k, v in self.max_joint_jerks.items()},
        )
        if self.default_max_jerk_rad_s3 is not None:
            object.__setattr__(
                self,
                "default_max_jerk_rad_s3",
                _validate_positive_finite(self.default_max_jerk_rad_s3, "default_max_jerk_rad_s3"),
            )
        if self.default_max_linear_jerk_m_s3 is not None:
            object.__setattr__(
                self,
                "default_max_linear_jerk_m_s3",
                _validate_positive_finite(self.default_max_linear_jerk_m_s3, "default_max_linear_jerk_m_s3"),
            )
        if self.max_step_rad is not None:
            object.__setattr__(self, "max_step_rad", _validate_positive_finite(self.max_step_rad, "max_step_rad"))
        if self.max_step_m is not None:
            object.__setattr__(self, "max_step_m", _validate_positive_finite(self.max_step_m, "max_step_m"))

        vscale = _validate_positive_finite(self.velocity_scale, "velocity_scale")
        if vscale > 1.0:
            raise ValueError("velocity_scale must be in (0, 1]")
        object.__setattr__(self, "velocity_scale", vscale)
        object.__setattr__(self, "servo_pos_gain", _validate_nonnegative_finite(self.servo_pos_gain, "servo_pos_gain"))
        object.__setattr__(self, "servo_ori_gain", _validate_nonnegative_finite(self.servo_ori_gain, "servo_ori_gain"))
        object.__setattr__(
            self, "max_linear_speed_m_s", _validate_positive_finite(self.max_linear_speed_m_s, "max_linear_speed_m_s")
        )
        object.__setattr__(
            self,
            "max_angular_speed_rad_s",
            _validate_positive_finite(self.max_angular_speed_rad_s, "max_angular_speed_rad_s"),
        )
        object.__setattr__(
            self, "limit_tolerance", _validate_nonnegative_finite(self.limit_tolerance, "limit_tolerance")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_mode": self.default_mode.value,
            "control_dt": self.control_dt,
            "angle_unit": self.angle_unit,
            "linear_unit": self.linear_unit,
            "joint_order": list(self.joint_order) if self.joint_order is not None else None,
            "driver_names": dict(self.driver_names),
            "motor_ids": dict(self.motor_ids),
            "joint_signs": dict(self.joint_signs),
            "joint_offsets": dict(self.joint_offsets),
            "joint_groups": {k: list(v) for k, v in self.joint_groups.items()},
            "position_limits": {k: [float(v[0]), float(v[1])] for k, v in self.position_limits.items()},
            "max_joint_velocities": dict(self.max_joint_velocities),
            "default_max_velocity_rad_s": self.default_max_velocity_rad_s,
            "default_max_linear_velocity_m_s": self.default_max_linear_velocity_m_s,
            "max_joint_accelerations": dict(self.max_joint_accelerations),
            "default_max_acceleration_rad_s2": self.default_max_acceleration_rad_s2,
            "default_max_linear_acceleration_m_s2": self.default_max_linear_acceleration_m_s2,
            "max_joint_jerks": dict(self.max_joint_jerks),
            "default_max_jerk_rad_s3": self.default_max_jerk_rad_s3,
            "default_max_linear_jerk_m_s3": self.default_max_linear_jerk_m_s3,
            "max_step_rad": self.max_step_rad,
            "max_step_m": self.max_step_m,
            "velocity_scale": self.velocity_scale,
            "servo_pos_gain": self.servo_pos_gain,
            "servo_ori_gain": self.servo_ori_gain,
            "max_linear_speed_m_s": self.max_linear_speed_m_s,
            "max_angular_speed_rad_s": self.max_angular_speed_rad_s,
            "limit_tolerance": self.limit_tolerance,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RobotControlSpec:
        return cls(
            default_mode=ControlMode.coerce(data.get("default_mode", ControlMode.POSITION)),
            control_dt=float(data.get("control_dt", 0.02)),
            angle_unit=str(data.get("angle_unit", "rad")),
            linear_unit=str(data.get("linear_unit", "m")),
            joint_order=tuple(data["joint_order"]) if data.get("joint_order") is not None else None,
            driver_names=data.get("driver_names", {}),
            motor_ids=data.get("motor_ids", {}),
            joint_signs=data.get("joint_signs", {}),
            joint_offsets=data.get("joint_offsets", {}),
            joint_groups={k: tuple(v) for k, v in data.get("joint_groups", {}).items()},
            position_limits={k: (float(v[0]), float(v[1])) for k, v in data.get("position_limits", {}).items()},
            max_joint_velocities=data.get("max_joint_velocities", {}),
            default_max_velocity_rad_s=float(data.get("default_max_velocity_rad_s", 2.0)),
            default_max_linear_velocity_m_s=float(data.get("default_max_linear_velocity_m_s", 0.5)),
            max_joint_accelerations=data.get("max_joint_accelerations", {}),
            default_max_acceleration_rad_s2=float(data.get("default_max_acceleration_rad_s2", 10.0)),
            default_max_linear_acceleration_m_s2=float(data.get("default_max_linear_acceleration_m_s2", 2.0)),
            max_joint_jerks=data.get("max_joint_jerks", {}),
            default_max_jerk_rad_s3=data.get("default_max_jerk_rad_s3"),
            default_max_linear_jerk_m_s3=data.get("default_max_linear_jerk_m_s3"),
            max_step_rad=data.get("max_step_rad"),
            max_step_m=data.get("max_step_m"),
            velocity_scale=float(data.get("velocity_scale", 1.0)),
            servo_pos_gain=float(data.get("servo_pos_gain", 4.0)),
            servo_ori_gain=float(data.get("servo_ori_gain", 4.0)),
            max_linear_speed_m_s=float(data.get("max_linear_speed_m_s", 0.5)),
            max_angular_speed_rad_s=float(data.get("max_angular_speed_rad_s", 1.5)),
            limit_tolerance=float(data.get("limit_tolerance", 1e-2)),
        )


class JointMapping:
    """Bidirectional converter between URDF active joints and external driver payloads."""

    def __init__(self, kinematics: RobotKinematics, spec: RobotControlSpec) -> None:
        self.kinematics = kinematics
        self.spec = spec
        active = kinematics.active_joint_names
        active_set = set(active)

        for field_name, mapping in (
            ("driver_names", spec.driver_names),
            ("motor_ids", spec.motor_ids),
            ("joint_signs", spec.joint_signs),
            ("joint_offsets", spec.joint_offsets),
            ("position_limits", spec.position_limits),
            ("max_joint_velocities", spec.max_joint_velocities),
            ("max_joint_accelerations", spec.max_joint_accelerations),
            ("max_joint_jerks", spec.max_joint_jerks),
        ):
            unknown = [k for k in mapping if k not in active_set]
            if unknown:
                raise ValueError(f"{field_name} references unknown active joints: {unknown}")

        for gname, members in spec.joint_groups.items():
            unknown = [m for m in members if m not in active_set]
            if unknown:
                raise ValueError(f"joint_groups['{gname}'] references unknown active joints: {unknown}")

        if spec.joint_order is not None:
            if set(spec.joint_order) != active_set:
                missing = sorted(active_set - set(spec.joint_order))
                extra = sorted(set(spec.joint_order) - active_set)
                raise ValueError(
                    f"joint_order must be a permutation of active joints (missing={missing}, extra={extra})"
                )
            ordered_urdf = spec.joint_order
        else:
            ordered_urdf = active

        channels: list[JointChannelSpec] = []
        for jname in ordered_urdf:
            q_idx = kinematics.joint_q_indices[jname]
            is_rev = bool(kinematics.revolute_mask[q_idx])
            unit = spec.angle_unit if is_rev else spec.linear_unit
            channels.append(
                JointChannelSpec(
                    urdf_name=jname,
                    driver_name=spec.driver_names.get(jname, jname),
                    motor_id=spec.motor_ids.get(jname),
                    sign=spec.joint_signs.get(jname, 1.0),
                    zero_offset=spec.joint_offsets.get(jname, 0.0),
                    is_revolute=is_rev,
                    unit=unit,
                )
            )
        driver_name_list = [ch.driver_name for ch in channels]
        if len(set(driver_name_list)) != len(driver_name_list):
            raise ValueError("Resolved driver joint names must be unique across all active joints")

        self.channels: tuple[JointChannelSpec, ...] = tuple(channels)
        self.urdf_order: tuple[str, ...] = active
        self.driver_urdf_order: tuple[str, ...] = tuple(ch.urdf_name for ch in self.channels)
        self.driver_names: tuple[str, ...] = tuple(ch.driver_name for ch in self.channels)

        # Indices mapping reduced URDF vector -> driver order.
        self._q_idx_in_driver_order = np.array(
            [kinematics.joint_q_indices[ch.urdf_name] for ch in self.channels], dtype=int
        )
        self._signs = np.array([ch.sign for ch in self.channels], dtype=float)
        self._offsets = np.array([ch.zero_offset for ch in self.channels], dtype=float)
        self._scales = np.array([ch.unit_scale for ch in self.channels], dtype=float)

        self._channel_by_urdf: dict[str, int] = {ch.urdf_name: i for i, ch in enumerate(self.channels)}
        self._channel_by_driver: dict[str, int] = {ch.driver_name: i for i, ch in enumerate(self.channels)}
        self._channel_by_motor: dict[int | str, int] = {
            ch.motor_id: i for i, ch in enumerate(self.channels) if ch.motor_id is not None
        }
        self._groups: dict[str, tuple[str, ...]] = {
            gname: tuple(members) for gname, members in spec.joint_groups.items()
        }

    def _to_urdf_vector(self, values: Mapping[str, float] | Sequence[float] | np.ndarray) -> np.ndarray:
        if isinstance(values, Mapping):
            return self.kinematics.q_from_dict(values, require_all=True)
        arr = np.asarray(values, dtype=float).reshape(-1)
        if arr.shape != (self.kinematics.nq,) or not np.isfinite(arr).all():
            raise ValueError(f"Expected finite vector of length {self.kinematics.nq}, got shape {arr.shape}")
        return arr

    def _extract_driver_vector(
        self,
        values: Sequence[float] | np.ndarray | Mapping[Any, float],
    ) -> np.ndarray:
        if isinstance(values, Mapping):
            out = np.empty(len(self.channels), dtype=float)
            filled = np.zeros(len(self.channels), dtype=bool)
            for key, raw in values.items():
                if key in self._channel_by_driver:
                    idx = self._channel_by_driver[key]
                elif key in self._channel_by_motor:
                    idx = self._channel_by_motor[key]
                elif key in self._channel_by_urdf:
                    idx = self._channel_by_urdf[key]
                else:
                    raise ValueError(f"Unknown driver key {key!r}")
                val = float(raw)
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite driver value for key {key!r}")
                if filled[idx]:
                    raise ValueError(f"Duplicate driver value targeting joint '{self.channels[idx].urdf_name}'")
                out[idx] = val
                filled[idx] = True
            if not filled.all():
                missing = [self.channels[i].driver_name for i in np.flatnonzero(~filled)]
                raise ValueError(f"Missing driver values for joints: {missing}")
            return out

        arr = np.asarray(values, dtype=float).reshape(-1)
        if arr.shape != (len(self.channels),) or not np.isfinite(arr).all():
            raise ValueError(
                f"Expected finite driver sequence of length {len(self.channels)}, got shape {arr.shape}"
            )
        return arr

    def urdf_to_driver_positions(
        self,
        q_urdf: Mapping[str, float] | Sequence[float] | np.ndarray,
    ) -> tuple[float, ...]:
        q = self._to_urdf_vector(q_urdf)
        q_ord = q[self._q_idx_in_driver_order]
        drv = self._scales * (self._signs * q_ord + self._offsets)
        return tuple(float(x) for x in drv)

    def driver_to_urdf_positions(
        self,
        values: Sequence[float] | np.ndarray | Mapping[Any, float],
    ) -> dict[str, float]:
        drv = self._extract_driver_vector(values)
        q_ord = self._signs * (drv / self._scales - self._offsets)
        q_vec = np.empty(self.kinematics.nq, dtype=float)
        q_vec[self._q_idx_in_driver_order] = q_ord
        return self.kinematics.q_to_dict(q_vec)

    def urdf_to_driver_rates(
        self,
        rates_urdf: Mapping[str, float] | Sequence[float] | np.ndarray,
    ) -> tuple[float, ...]:
        """Convert URDF SI velocities, deltas, or accelerations to driver units/signs."""
        vec = self._to_urdf_vector(rates_urdf)
        ord_vec = vec[self._q_idx_in_driver_order]
        drv = self._scales * self._signs * ord_vec
        return tuple(float(x) for x in drv)

    def driver_to_urdf_rates(
        self,
        values: Sequence[float] | np.ndarray | Mapping[Any, float],
    ) -> dict[str, float]:
        """Convert driver velocities, deltas, or accelerations to URDF SI units."""
        drv = self._extract_driver_vector(values)
        urdf_ord = self._signs * (drv / self._scales)
        vec = np.empty(self.kinematics.nq, dtype=float)
        vec[self._q_idx_in_driver_order] = urdf_ord
        return self.kinematics.q_to_dict(vec)

    def urdf_to_driver_velocities(
        self,
        v_urdf: Mapping[str, float] | Sequence[float] | np.ndarray,
    ) -> tuple[float, ...]:
        return self.urdf_to_driver_rates(v_urdf)

    def driver_to_urdf_velocities(
        self,
        values: Sequence[float] | np.ndarray | Mapping[Any, float],
    ) -> dict[str, float]:
        return self.driver_to_urdf_rates(values)

    def urdf_to_driver_deltas(
        self,
        dq_urdf: Mapping[str, float] | Sequence[float] | np.ndarray,
    ) -> tuple[float, ...]:
        return self.urdf_to_driver_rates(dq_urdf)

    def driver_to_urdf_deltas(
        self,
        values: Sequence[float] | np.ndarray | Mapping[Any, float],
    ) -> dict[str, float]:
        return self.driver_to_urdf_rates(values)

    def format_driver_payload(
        self,
        driver_values: Sequence[float],
    ) -> tuple[
        tuple[float, ...],
        dict[str, float],
        dict[int | str, float],
        dict[str, dict[str, float]],
    ]:
        ordered = tuple(float(x) for x in driver_values)
        if len(ordered) != len(self.channels):
            raise ValueError(f"Expected {len(self.channels)} driver values, got {len(ordered)}")
        by_name: dict[str, float] = {}
        by_motor_id: dict[int | str, float] = {}
        by_urdf: dict[str, float] = {}
        for ch, val in zip(self.channels, ordered):
            by_name[ch.driver_name] = val
            by_urdf[ch.urdf_name] = val
            if ch.motor_id is not None:
                by_motor_id[ch.motor_id] = val
        groups: dict[str, dict[str, float]] = {}
        for gname, members in self._groups.items():
            groups[gname] = {
                self.channels[self._channel_by_urdf[m]].driver_name: by_urdf[m]
                for m in members
            }
        return ordered, by_name, by_motor_id, groups

    def split_urdf_groups(self, urdf_values: Mapping[str, float]) -> dict[str, dict[str, float]]:
        return {
            gname: {m: float(urdf_values[m]) for m in members}
            for gname, members in self._groups.items()
        }


class SafetyGuard:
    """Stateful dynamics and hard-limit envelope guard for safe command emission."""

    def __init__(self, kinematics: RobotKinematics, spec: RobotControlSpec) -> None:
        self.kinematics = kinematics
        self.spec = spec
        nq = kinematics.nq
        names = kinematics.active_joint_names

        lo = kinematics.lower_limits.copy()
        hi = kinematics.upper_limits.copy()
        lo[kinematics.continuous_mask] = -math.inf
        hi[kinematics.continuous_mask] = math.inf
        for jname, (s_lo, s_hi) in spec.position_limits.items():
            idx = kinematics.joint_q_indices[jname]
            lo[idx] = max(lo[idx], s_lo)
            hi[idx] = min(hi[idx], s_hi)
            if lo[idx] > hi[idx]:
                raise ValueError(
                    f"Effective position limits for joint '{jname}' are empty: [{lo[idx]}, {hi[idx]}]"
                )
        self.lower_limits = lo
        self.upper_limits = hi

        max_vel = np.empty(nq, dtype=float)
        max_acc = np.empty(nq, dtype=float)
        max_jerk = np.full(nq, math.inf, dtype=float)
        max_step = np.full(nq, math.inf, dtype=float)

        for jname in names:
            i = kinematics.joint_q_indices[jname]
            is_rev = bool(kinematics.revolute_mask[i])
            if jname in spec.max_joint_velocities:
                v_lim = spec.max_joint_velocities[jname]
            else:
                urdf_v = float(kinematics.velocity_limits[i])
                if math.isfinite(urdf_v) and urdf_v > 0.0:
                    v_lim = urdf_v
                else:
                    v_lim = spec.default_max_velocity_rad_s if is_rev else spec.default_max_linear_velocity_m_s
            max_vel[i] = v_lim * spec.velocity_scale

            if jname in spec.max_joint_accelerations:
                max_acc[i] = spec.max_joint_accelerations[jname]
            else:
                max_acc[i] = (
                    spec.default_max_acceleration_rad_s2 if is_rev else spec.default_max_linear_acceleration_m_s2
                )

            if jname in spec.max_joint_jerks:
                max_jerk[i] = spec.max_joint_jerks[jname]
            else:
                default_j = spec.default_max_jerk_rad_s3 if is_rev else spec.default_max_linear_jerk_m_s3
                if default_j is not None:
                    max_jerk[i] = default_j

            default_step = spec.max_step_rad if is_rev else spec.max_step_m
            if default_step is not None:
                max_step[i] = default_step

        self.max_velocities = max_vel
        self.max_accelerations = max_acc
        self.max_jerks = max_jerk
        self.max_steps = max_step

        self.q = np.clip(kinematics.nominal_q.copy(), self.lower_limits, self.upper_limits)
        self.v = np.zeros(nq, dtype=float)
        self.a = np.zeros(nq, dtype=float)
        self.initialized = False

    def reset(
        self,
        q: Sequence[float] | np.ndarray | None = None,
        v: Sequence[float] | np.ndarray | None = None,
        a: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        nq = self.kinematics.nq
        if q is None:
            q_arr = np.clip(self.kinematics.nominal_q.copy(), self.lower_limits, self.upper_limits)
        else:
            q_arr = np.asarray(q, dtype=float).reshape(-1)
            if q_arr.shape != (nq,) or not np.isfinite(q_arr).all():
                raise ValueError(f"reset q must be a finite vector of length {nq}")
            tol = self.spec.limit_tolerance
            if np.any(q_arr < self.lower_limits - tol) or np.any(q_arr > self.upper_limits + tol):
                raise ValueError("reset q is outside hard joint limits beyond limit_tolerance")
            q_arr = np.clip(q_arr, self.lower_limits, self.upper_limits)

        v_arr = np.zeros(nq, dtype=float) if v is None else np.asarray(v, dtype=float).reshape(-1).copy()
        a_arr = np.zeros(nq, dtype=float) if a is None else np.asarray(a, dtype=float).reshape(-1).copy()
        if v_arr.shape != (nq,) or not np.isfinite(v_arr).all():
            raise ValueError(f"reset v must be a finite vector of length {nq}")
        if a_arr.shape != (nq,) or not np.isfinite(a_arr).all():
            raise ValueError(f"reset a must be a finite vector of length {nq}")

        self.q = q_arr
        self.v = np.clip(v_arr, -self.max_velocities, self.max_velocities)
        self.a = np.clip(a_arr, -self.max_accelerations, self.max_accelerations)
        self.initialized = True

    @staticmethod
    def _d_stop_from_zero_a(v: float, a_lim: float, j_lim: float) -> float:
        """Exact continuous-time S-curve stopping distance from (v >= 0, a = 0) to (0, 0)."""
        if v <= 0.0:
            return 0.0
        if v <= (a_lim * a_lim) / j_lim:
            return v * math.sqrt(v / j_lim)
        return (v * v) / (2.0 * a_lim) + 0.5 * v * a_lim / j_lim

    @classmethod
    def _d_stop_jerk(cls, v: float, a: float, a_lim: float, j_lim: float, dt: float) -> float:
        """Stopping distance from (v >= 0, a) to (0, 0) under (a_lim, j_lim)."""
        if v <= 0.0:
            return 0.0
        if a > 0.0:
            t1 = a / j_lim
            v1 = v + 0.5 * a * t1
            d1 = v * t1 + (1.0 / 3.0) * a * t1 * t1 + 0.5 * (v1 - v) * dt
            return d1 + cls._d_stop_from_zero_a(v1, a_lim, j_lim)
        t_up = -a / j_lim
        dv_up = 0.5 * (-a) * t_up
        if v <= dv_up:
            # Already decelerating fast enough to reach v=0 while ramping a -> 0.
            return 0.5 * v * t_up
        v_eq = v + dv_up
        d_rem = cls._d_stop_from_zero_a(v_eq, a_lim, j_lim) - (
            v_eq * t_up - (1.0 / 6.0) * j_lim * (t_up ** 3)
        )
        return max(0.0, d_rem)

    @classmethod
    def _max_jerk_safe_velocity(
        cls,
        dist: float,
        v_prev: float,
        a_prev: float,
        a_lim: float,
        j_lim: float,
        dt: float,
    ) -> float:
        """Largest v_next >= 0 reachable within jerk/accel bounds that can stop in ``dist``."""
        if dist <= 0.0:
            return 0.0
        a_lo = max(-a_lim, a_prev - j_lim * dt)
        a_hi = min(a_lim, a_prev + j_lim * dt)

        def _needed(a_cand: float) -> float:
            v_cand = v_prev + a_cand * dt
            if v_cand <= 0.0:
                return 0.0
            return v_cand * dt + cls._d_stop_jerk(v_cand, a_cand, a_lim, j_lim, dt)

        if _needed(a_hi) <= dist:
            return max(0.0, v_prev + a_hi * dt)
        if _needed(a_lo) > dist:
            # Decelerate as fast as jerk allows, capped by finite-accel hard-stop envelope.
            v_jerk_brake = max(0.0, v_prev + a_lo * dt)
            a_dt = a_lim * dt
            v_acc_brake = min(dist / dt, a_dt * (-0.5 + math.sqrt(0.25 + 2.0 * dist / (a_dt * dt))))
            return min(v_jerk_brake, v_acc_brake)

        lo_a, hi_a = a_lo, a_hi
        for _ in range(18):
            mid = 0.5 * (lo_a + hi_a)
            if _needed(mid) <= dist:
                lo_a = mid
            else:
                hi_a = mid
        return max(0.0, v_prev + lo_a * dt)

    @staticmethod
    def _stopping_velocity_scalar(dist: float, a_lim: float, j_lim: float, dt: float) -> float:
        """Maximum velocity that can stop within ``dist`` under (a_lim, optional j_lim)."""
        if dist <= 0.0:
            return 0.0
        v_one_step = dist / dt
        a_dt = a_lim * dt
        v_acc = a_dt * (-0.5 + math.sqrt(0.25 + 2.0 * dist / (a_dt * dt)))
        v_lim = min(v_one_step, v_acc)
        if math.isfinite(j_lim):
            d_trans = (a_lim ** 3) / (j_lim * j_lim)
            if dist <= d_trans:
                v_jerk = (dist * dist * j_lim) ** (1.0 / 3.0)
            else:
                half = 0.5 * a_lim * a_lim / j_lim
                v_jerk = -half + math.sqrt(half * half + 2.0 * a_lim * dist)
            v_lim = min(v_lim, v_jerk)
        return max(0.0, v_lim)

    def _stopping_velocity(
        self,
        dist: np.ndarray,
        dt: float,
        *,
        v_toward: np.ndarray | None = None,
        a_toward: np.ndarray | None = None,
    ) -> np.ndarray:
        """Vectorized stopping-velocity envelope respecting accel and optional jerk limits."""
        out = np.zeros_like(dist, dtype=float)
        for i in range(dist.size):
            d = float(dist[i])
            if d <= 0.0:
                continue
            j_lim = float(self.max_jerks[i])
            a_lim = float(self.max_accelerations[i])
            if math.isfinite(j_lim) and v_toward is not None and a_toward is not None:
                out[i] = min(
                    d / dt,
                    self._max_jerk_safe_velocity(d, float(v_toward[i]), float(a_toward[i]), a_lim, j_lim, dt),
                )
            else:
                out[i] = self._stopping_velocity_scalar(d, a_lim, j_lim, dt)
        return out

    def _braking_velocity_bounds(self, q_ref: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Discrete-time braking velocities preventing position-limit overshoot."""
        nq = q_ref.size
        v_brake_lo = np.full(nq, math.inf, dtype=float)
        v_brake_hi = np.full(nq, math.inf, dtype=float)

        finite_hi = np.isfinite(self.upper_limits)
        if np.any(finite_hi):
            d_hi = np.maximum(0.0, self.upper_limits - q_ref)
            v_hi_all = self._stopping_velocity(d_hi, dt, v_toward=self.v, a_toward=self.a)
            v_brake_hi[finite_hi] = v_hi_all[finite_hi]

        finite_lo = np.isfinite(self.lower_limits)
        if np.any(finite_lo):
            d_lo = np.maximum(0.0, q_ref - self.lower_limits)
            v_lo_all = self._stopping_velocity(d_lo, dt, v_toward=-self.v, a_toward=-self.a)
            v_brake_lo[finite_lo] = v_lo_all[finite_lo]

        return -v_brake_lo, v_brake_hi

    def _clamp_velocity_core(
        self,
        v_des: np.ndarray,
        dt: float,
        *,
        q_ref: np.ndarray | None = None,
        exact_q_target: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, tuple[str, ...]]:
        dt = _validate_positive_finite(dt, "dt")
        v_des_arr = np.asarray(v_des, dtype=float).reshape(-1)
        if v_des_arr.shape != (self.kinematics.nq,) or not np.isfinite(v_des_arr).all():
            raise ValueError("Desired velocity contains non-finite values or has wrong shape")

        if q_ref is not None:
            q_base = np.asarray(q_ref, dtype=float).reshape(-1)
            if q_base.shape != (self.kinematics.nq,) or not np.isfinite(q_base).all():
                raise ValueError("q_ref must be a finite vector matching nq")
            tol = self.spec.limit_tolerance
            if np.any(q_base < self.lower_limits - tol) or np.any(q_base > self.upper_limits + tol):
                raise ValueError("Measured joint position is outside hard limits beyond limit_tolerance")
            q_base = np.clip(q_base, self.lower_limits, self.upper_limits)
            if not self.initialized:
                self.q = q_base.copy()
                self.v.fill(0.0)
                self.a.fill(0.0)
                self.initialized = True
        else:
            q_base = self.q.copy()
            self.initialized = True

        reasons: list[str] = []
        v_prev = self.v
        a_prev = self.a

        # Individual envelopes.
        vel_lo, vel_hi = -self.max_velocities, self.max_velocities
        step_v = self.max_steps / dt
        step_lo, step_hi = -step_v, step_v
        brake_lo, brake_hi = self._braking_velocity_bounds(q_base, dt)

        # Hard envelope (always contains 0.0).
        hard_lo = np.maximum(np.maximum(vel_lo, step_lo), brake_lo)
        hard_hi = np.minimum(np.minimum(vel_hi, step_hi), brake_hi)

        # Acceleration envelope.
        acc_lo = v_prev - self.max_accelerations * dt
        acc_hi = v_prev + self.max_accelerations * dt

        # Optional jerk envelope (only active on joints with finite max_jerks).
        has_jerk = np.isfinite(self.max_jerks)
        jerk_lo = acc_lo.copy()
        jerk_hi = acc_hi.copy()
        if np.any(has_jerk):
            a_min_j = np.maximum(-self.max_accelerations[has_jerk], a_prev[has_jerk] - self.max_jerks[has_jerk] * dt)
            a_max_j = np.minimum(self.max_accelerations[has_jerk], a_prev[has_jerk] + self.max_jerks[has_jerk] * dt)
            jerk_lo[has_jerk] = v_prev[has_jerk] + a_min_j * dt
            jerk_hi[has_jerk] = v_prev[has_jerk] + a_max_j * dt

        # Combine envelopes with priority: hard limits > acceleration > jerk.
        lo = np.maximum(hard_lo, acc_lo)
        hi = np.minimum(hard_hi, acc_hi)
        infeasible_acc = lo > hi
        if np.any(infeasible_acc):
            # Pull toward hard bounds if previous velocity exceeded braking capacity.
            fallback = np.where(acc_lo > hard_hi, hard_hi, hard_lo)
            lo = np.where(infeasible_acc, fallback, lo)
            hi = np.where(infeasible_acc, fallback, hi)

        if np.any(has_jerk):
            lo_j = np.maximum(lo, jerk_lo)
            hi_j = np.minimum(hi, jerk_hi)
            feasible_j = lo_j <= hi_j
            # If jerk interval lies outside [lo, hi], pull toward the nearest feasible bound
            # rather than allowing an unbounded acceleration jump.
            nearest_j = np.where(jerk_lo > hi, hi, lo)
            lo = np.where(feasible_j, lo_j, nearest_j)
            hi = np.where(feasible_j, hi_j, nearest_j)

        v_cmd = np.clip(v_des_arr, lo, hi)
        eps = 1e-12
        clamped_mask = np.abs(v_cmd - v_des_arr) > eps
        if np.any(clamped_mask):
            if np.any((v_des_arr < vel_lo - eps) | (v_des_arr > vel_hi + eps)):
                reasons.append("velocity_limit")
            if np.any((v_des_arr < step_lo - eps) | (v_des_arr > step_hi + eps)):
                reasons.append("step_cap")
            if np.any((v_des_arr < brake_lo - eps) | (v_des_arr > brake_hi + eps)):
                reasons.append("position_limit")
            if np.any((v_des_arr < acc_lo - eps) | (v_des_arr > acc_hi + eps)):
                reasons.append("acceleration_limit")
            if np.any(has_jerk) and np.any((v_des_arr < jerk_lo - eps) | (v_des_arr > jerk_hi + eps)):
                reasons.append("jerk_limit")

        q_next = q_base + v_cmd * dt
        if exact_q_target is not None:
            unclamped = ~clamped_mask
            q_next = np.where(unclamped, exact_q_target, q_next)

        out_of_pos = (q_next < self.lower_limits - eps) | (q_next > self.upper_limits + eps)
        if np.any(out_of_pos) and "position_limit" not in reasons:
            reasons.append("position_limit")
        q_next = np.clip(q_next, self.lower_limits, self.upper_limits)

        dq = q_next - q_base
        v_actual = dq / dt
        a_actual = (v_actual - v_prev) / dt

        # Final invariant check: never emit non-finite values.
        if not (np.isfinite(q_next).all() and np.isfinite(v_actual).all() and np.isfinite(a_actual).all()):
            q_next = q_base.copy()
            v_actual = np.zeros_like(q_base)
            a_actual = np.zeros_like(q_base)
            dq = np.zeros_like(q_base)
            reasons.append("nonfinite_fallback")

        self.q = q_next.copy()
        self.v = v_actual.copy()
        self.a = a_actual.copy()
        return q_next, v_actual, dq, bool(reasons), tuple(reasons)

    def apply_position_target(
        self,
        q_des: Sequence[float] | np.ndarray,
        dt: float,
        *,
        q_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, tuple[str, ...]]:
        dt = _validate_positive_finite(dt, "dt")
        q_target = np.asarray(q_des, dtype=float).reshape(-1)
        if q_target.shape != (self.kinematics.nq,) or not np.isfinite(q_target).all():
            raise ValueError("Target joint vector contains non-finite values or has wrong shape")
        q_base = self.q if q_ref is None else np.clip(np.asarray(q_ref, dtype=float).reshape(-1), self.lower_limits, self.upper_limits)
        if np.any(self.kinematics.continuous_mask):
            q_target = q_target.copy()
            for j in np.flatnonzero(self.kinematics.continuous_mask):
                q_target[j] = q_base[j] + math.remainder(q_target[j] - q_base[j], math.tau)
        clipped_target = np.clip(q_target, self.lower_limits, self.upper_limits)
        pos_clipped = bool(np.any(np.abs(clipped_target - q_target) > 1e-12))
        err = clipped_target - q_base
        v_raw = err / dt
        # Time-optimal zero-overshoot velocity profile toward clipped_target.
        v_toward = np.where(err >= 0.0, self.v, -self.v)
        a_toward = np.where(err >= 0.0, self.a, -self.a)
        v_stop = self._stopping_velocity(np.abs(err), dt, v_toward=v_toward, a_toward=a_toward)
        v_des = np.sign(err) * v_stop
        braking_target = bool(np.any(np.abs(v_raw) > v_stop + 1e-12))
        can_snap = np.abs(v_raw - v_des) <= 1e-12
        q_next, v_act, dq, clamped, reasons = self._clamp_velocity_core(
            v_des,
            dt,
            q_ref=q_ref,
            exact_q_target=np.where(can_snap, clipped_target, q_base + v_des * dt),
        )
        if braking_target and "acceleration_limit" not in reasons:
            reasons = (*reasons, "acceleration_limit")
            clamped = True
        if pos_clipped and "position_limit" not in reasons:
            reasons = (*reasons, "position_limit")
            clamped = True
        return q_next, v_act, dq, clamped, reasons

    def apply_velocity_target(
        self,
        v_des: Sequence[float] | np.ndarray,
        dt: float,
        *,
        q_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, tuple[str, ...]]:
        return self._clamp_velocity_core(np.asarray(v_des, dtype=float), dt, q_ref=q_ref)

    def hold_safe(
        self,
        dt: float,
        *,
        q_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, tuple[str, ...]]:
        """Safely decelerate to zero velocity without violating dynamics or limits."""
        return self._clamp_velocity_core(np.zeros(self.kinematics.nq, dtype=float), dt, q_ref=q_ref)


@dataclass(frozen=True)
class TrajectoryPoint:
    """Single timestamped sample along a dynamically feasible joint trajectory."""

    time_s: float
    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray
    joint_positions: dict[str, float]
    joint_velocities: dict[str, float]
    joint_accelerations: dict[str, float]
    driver_positions: tuple[float, ...]
    driver_velocities: tuple[float, ...]
    driver_accelerations: tuple[float, ...]
    driver_by_name: dict[str, float]
    driver_by_motor_id: dict[int | str, float]
    driver_groups: dict[str, dict[str, float]]


@dataclass(frozen=True)
class ControlCommand:
    """Unified command output emitted by UniversalIKController across all control modes."""

    mode: ControlMode
    success: bool
    q: np.ndarray
    qd: np.ndarray
    dq: np.ndarray
    joint_positions: dict[str, float]
    joint_velocities: dict[str, float]
    joint_deltas: dict[str, float]
    driver_values: tuple[float, ...]
    driver_by_name: dict[str, float]
    driver_by_motor_id: dict[int | str, float]
    driver_groups: dict[str, dict[str, float]]
    urdf_groups: dict[str, dict[str, float]]
    clamped: bool
    clamp_reasons: tuple[str, ...]
    dt: float
    solve_time_s: float
    message: str
    trajectory: tuple[TrajectoryPoint, ...] = ()
    ik_result: IKResult | None = None
    velocity_result: VelocityResult | None = None


def _eval_quintic_phase(t: float, duration: float) -> tuple[float, float, float]:
    """Evaluate C2 minimum-jerk phase s(t), s'(t), s''(t) on [0, duration]."""
    if duration <= 0.0:
        return 1.0, 0.0, 0.0
    tau = min(1.0, max(0.0, t / duration))
    t2 = tau * tau
    t3 = t2 * tau
    t4 = t3 * tau
    t5 = t4 * tau
    s = 10.0 * t3 - 15.0 * t4 + 6.0 * t5
    ds = (30.0 * t2 - 60.0 * t3 + 30.0 * t4) / duration
    dds = (60.0 * tau - 180.0 * t2 + 120.0 * t3) / (duration * duration)
    return s, ds, dds


def _eval_trapezoidal_phase(t: float, duration: float, t_accel: float) -> tuple[float, float, float]:
    """Evaluate symmetric trapezoidal/triangular phase s(t), s'(t), s''(t) on [0, duration]."""
    if duration <= 0.0:
        return 1.0, 0.0, 0.0
    t_clamped = min(duration, max(0.0, t))
    t_a = min(0.5 * duration, max(1e-12, t_accel))
    v_peak = 1.0 / (duration - t_a)
    a_peak = v_peak / t_a
    if t_clamped < t_a:
        s = 0.5 * a_peak * t_clamped * t_clamped
        ds = a_peak * t_clamped
        dds = a_peak
    elif t_clamped <= duration - t_a:
        s = 0.5 * a_peak * t_a * t_a + v_peak * (t_clamped - t_a)
        ds = v_peak
        dds = 0.0
    else:
        rem = duration - t_clamped
        s = 1.0 - 0.5 * a_peak * rem * rem
        ds = a_peak * rem
        dds = -a_peak
    return min(1.0, max(0.0, s)), ds, dds


def _segment_timing_quintic(
    delta: np.ndarray,
    max_vel: np.ndarray,
    max_acc: np.ndarray,
    max_jerk: np.ndarray,
    min_duration: float,
) -> float:
    abs_d = np.abs(delta)
    if float(np.max(abs_d)) <= 1e-12:
        return 0.0
    t_vel = float(np.max(1.875 * abs_d / max_vel))
    t_acc = float(np.max(np.sqrt((10.0 / math.sqrt(3.0)) * abs_d / max_acc)))
    t_req = max(t_vel, t_acc, min_duration)
    finite_j = np.isfinite(max_jerk)
    if np.any(finite_j):
        t_jerk = float(np.max(np.cbrt(60.0 * abs_d[finite_j] / max_jerk[finite_j])))
        t_req = max(t_req, t_jerk)
    return t_req


def _segment_timing_trapezoidal(
    delta: np.ndarray,
    max_vel: np.ndarray,
    max_acc: np.ndarray,
    min_duration: float,
) -> tuple[float, float]:
    abs_d = np.abs(delta)
    moving = abs_d > 1e-12
    if not np.any(moving):
        return 0.0, 0.0
    s_v = float(np.min(max_vel[moving] / abs_d[moving]))
    s_a = float(np.min(max_acc[moving] / abs_d[moving]))
    if s_v * s_v <= s_a:
        t_a = s_v / s_a
        duration = 1.0 / s_v + t_a
    else:
        t_a = math.sqrt(1.0 / s_a)
        duration = 2.0 * t_a
    if duration < min_duration:
        scale = min_duration / duration
        duration = min_duration
        t_a *= scale
    return duration, t_a


class UniversalIKController:
    """Unified multi-robot controller supporting position, velocity, delta, and trajectory modes."""

    def __init__(
        self,
        robot_config: RobotConfig,
        *,
        position_config: PositionIKConfig | None = None,
        velocity_config: VelocityIKConfig | None = None,
        line_config: LineTrackingConfig | None = None,
        control_spec: RobotControlSpec | None = None,
        calibration: CalibrationProfile | None = None,
        kinematics: RobotKinematics | None = None,
        collision_model: CollisionModel | None = None,
        motion_config: NaturalMotionConfig | None = None,
        strict_urdf_check: bool = False,
    ) -> None:
        self.robot_config = robot_config
        self.position_config = position_config or PositionIKConfig()
        self.velocity_config = velocity_config or VelocityIKConfig()
        self.line_config = line_config or LineTrackingConfig()
        self.control_spec = control_spec or RobotControlSpec()
        self.kinematics = kinematics or RobotKinematics(robot_config, strict_urdf_check=strict_urdf_check)
        self.position_ik = GeneralPositionIK(
            robot_config, self.position_config, kinematics=self.kinematics
        )
        self._velocity_ik: GeneralVelocityIK | None = None
        self.collision_model: CollisionModel | None = collision_model
        self.motion_config: NaturalMotionConfig | None = motion_config
        self._motion_planner: NaturalMotionPlanner | None = None
        self.calibration = calibration
        if calibration is not None and calibration.config_fingerprint != self.kinematics.config_fingerprint():
            raise ValueError("CalibrationProfile config_fingerprint does not match RobotKinematics")

        self.mapping = JointMapping(self.kinematics, self.control_spec)
        self.safety = SafetyGuard(self.kinematics, self.control_spec)

    @classmethod
    def from_profile(
        cls,
        profile: RobotProfile,
        *,
        calibration: CalibrationProfile | None = None,
        kinematics: RobotKinematics | None = None,
        collision_model: CollisionModel | None = None,
        motion_config: NaturalMotionConfig | None = None,
    ) -> UniversalIKController:
        return cls(
            profile.robot_config,
            position_config=profile.position_config,
            velocity_config=profile.velocity_config,
            control_spec=profile.control_spec,
            calibration=calibration,
            kinematics=kinematics,
            collision_model=collision_model,
            motion_config=motion_config,
        )

    @property
    def motion_planner(self) -> NaturalMotionPlanner:
        """Lazily constructed NaturalMotionPlanner synced with this controller's collision model."""
        if self._motion_planner is None:
            from .motion import NaturalMotionPlanner

            self._motion_planner = NaturalMotionPlanner(
                self.position_ik,
                collision_model=self.collision_model,
                config=self.motion_config,
                velocity_ik=self._velocity_ik,
                calibration=self.calibration,
                mapping=self.mapping,
                control_spec=self.control_spec,
            )
        else:
            self._motion_planner.collision_model = self.collision_model
            if self.motion_config is not None:
                self._motion_planner.config = self.motion_config
        return self._motion_planner

    @property
    def velocity_ik(self) -> GeneralVelocityIK:
        if self._velocity_ik is None:
            self._velocity_ik = GeneralVelocityIK(
                self.robot_config,
                self.velocity_config,
                self.line_config,
                kinematics=self.kinematics,
                strict_urdf_check=False,
            )
        return self._velocity_ik

    @property
    def state_q(self) -> np.ndarray:
        return self.safety.q.copy()

    @property
    def state_v(self) -> np.ndarray:
        return self.safety.v.copy()

    @property
    def state_positions(self) -> dict[str, float]:
        return self.kinematics.q_to_dict(self.safety.q)

    def from_driver_positions(
        self,
        values: Sequence[float] | np.ndarray | Mapping[Any, float],
    ) -> dict[str, float]:
        """Convert external driver joint positions into URDF SI joint positions."""
        return self.mapping.driver_to_urdf_positions(values)

    def to_driver_positions(
        self,
        positions: Mapping[str, float] | Sequence[float] | np.ndarray,
    ) -> tuple[float, ...]:
        """Convert URDF SI joint positions into ordered external driver values."""
        return self.mapping.urdf_to_driver_positions(positions)

    def reset(
        self,
        q: Sequence[float] | np.ndarray | Mapping[Any, float] | None = None,
        *,
        v: Sequence[float] | np.ndarray | Mapping[Any, float] | None = None,
        from_driver: bool = False,
    ) -> None:
        """Reset internal controller state to a known robot configuration."""
        q_vec: np.ndarray | None
        if q is None:
            q_vec = None
        elif from_driver:
            q_vec = self.kinematics.q_from_dict(self.mapping.driver_to_urdf_positions(q))
        elif isinstance(q, Mapping):
            q_vec = self.kinematics.q_from_dict(q, require_all=True)
        else:
            q_vec = np.asarray(q, dtype=float)

        v_vec: np.ndarray | None
        if v is None:
            v_vec = None
        elif from_driver:
            v_vec = self.kinematics.q_from_dict(self.mapping.driver_to_urdf_velocities(v))
        elif isinstance(v, Mapping):
            v_vec = self.kinematics.q_from_dict(v, require_all=True)
        else:
            v_vec = np.asarray(v, dtype=float)

        self.safety.reset(q_vec, v_vec)

    def _resolve_q_ref(
        self,
        q_measured: Sequence[float] | np.ndarray | Mapping[str, float] | None,
        q_measured_driver: Sequence[float] | np.ndarray | Mapping[Any, float] | None,
    ) -> np.ndarray | None:
        if q_measured is not None and q_measured_driver is not None:
            raise ValueError("Provide at most one of q_measured or q_measured_driver")
        if q_measured_driver is not None:
            urdf_dict = self.mapping.driver_to_urdf_positions(q_measured_driver)
            return self.kinematics.q_from_dict(urdf_dict, require_all=True)
        if q_measured is not None:
            if isinstance(q_measured, Mapping):
                return self.kinematics.q_from_dict(q_measured, require_all=True)
            arr = np.asarray(q_measured, dtype=float).reshape(-1)
            if arr.shape != (self.kinematics.nq,) or not np.isfinite(arr).all():
                raise ValueError(f"q_measured must be a finite vector of length {self.kinematics.nq}")
            return arr
        return None

    def _resolve_calibration(self, calibration: CalibrationProfile | None) -> CalibrationProfile | None:
        cal = self.calibration if calibration is None else calibration
        if cal is not None and cal.config_fingerprint != self.kinematics.config_fingerprint():
            raise ValueError("CalibrationProfile config_fingerprint does not match RobotKinematics")
        return cal

    def _build_command(
        self,
        *,
        mode: ControlMode,
        success: bool,
        q: np.ndarray,
        qd: np.ndarray,
        dq: np.ndarray,
        clamped: bool,
        clamp_reasons: tuple[str, ...],
        dt: float,
        solve_time_s: float,
        message: str,
        trajectory: tuple[TrajectoryPoint, ...] = (),
        ik_result: IKResult | None = None,
        velocity_result: VelocityResult | None = None,
    ) -> ControlCommand:
        pos_dict = self.kinematics.q_to_dict(q)
        vel_dict = self.kinematics.q_to_dict(qd)
        delta_dict = self.kinematics.q_to_dict(dq)

        if mode == ControlMode.VELOCITY:
            raw_driver = self.mapping.urdf_to_driver_velocities(qd)
            urdf_groups = self.mapping.split_urdf_groups(vel_dict)
        elif mode == ControlMode.DELTA_POSITION:
            raw_driver = self.mapping.urdf_to_driver_deltas(dq)
            urdf_groups = self.mapping.split_urdf_groups(delta_dict)
        else:
            raw_driver = self.mapping.urdf_to_driver_positions(q)
            urdf_groups = self.mapping.split_urdf_groups(pos_dict)

        driver_vals, by_name, by_motor_id, driver_groups = self.mapping.format_driver_payload(raw_driver)
        return ControlCommand(
            mode=mode,
            success=success,
            q=q.copy(),
            qd=qd.copy(),
            dq=dq.copy(),
            joint_positions=pos_dict,
            joint_velocities=vel_dict,
            joint_deltas=delta_dict,
            driver_values=driver_vals,
            driver_by_name=by_name,
            driver_by_motor_id=by_motor_id,
            driver_groups=driver_groups,
            urdf_groups=urdf_groups,
            clamped=clamped,
            clamp_reasons=clamp_reasons,
            dt=dt,
            solve_time_s=solve_time_s,
            message=message,
            trajectory=trajectory,
            ik_result=ik_result,
            velocity_result=velocity_result,
        )

    def _pose_error_twists(
        self,
        targets: Mapping[str, Any],
        q_cur: np.ndarray,
        cal: CalibrationProfile | None,
        *,
        task_mode_override: str | Mapping[str, str] | None = None,
        task_weights_override: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
    ) -> dict[str, Twist]:
        """Convert Cartesian pose targets into bounded proportional servo twists in base frame."""
        if not isinstance(targets, Mapping) or not targets:
            raise ValueError("targets must be a non-empty mapping of end-effector name -> Pose")
        ee_names = tuple(targets.keys())
        if cal is not None:
            current_poses = cal.forward_physical_kinematics(q_cur, self.kinematics, ee_names=ee_names)
        else:
            current_poses = self.kinematics.forward_kinematics(q_cur, ee_names=ee_names)

        spec = self.control_spec
        twists: dict[str, Twist] = {}
        ee_cfg_by_name = {ee.name: ee for ee in self.robot_config.end_effectors}
        vel_mode = getattr(self.velocity_config, "task_mode", None)
        vel_weights = getattr(self.velocity_config, "task_weights", None)

        for ee_name, raw_target in targets.items():
            target = Pose.from_any(raw_target)
            cur = current_poses[ee_name]
            e_p = target.position - cur.position
            e_r = np.asarray(pin.log3(target.rotation @ cur.rotation.T), dtype=float)

            # Resolve per-EE task_mode and task_weights priority: call > VelocityIKConfig > EndEffectorConfig.
            ee_cfg = ee_cfg_by_name[ee_name]
            if isinstance(task_mode_override, Mapping):
                eff_mode = task_mode_override.get(ee_name, vel_mode or getattr(ee_cfg, "task_mode", "pose"))
            elif task_mode_override is not None:
                eff_mode = task_mode_override
            else:
                eff_mode = vel_mode or getattr(ee_cfg, "task_mode", "pose")

            if isinstance(task_weights_override, Mapping):
                eff_weights = task_weights_override.get(ee_name, vel_weights or getattr(ee_cfg, "task_weights", None))
            elif task_weights_override is not None:
                eff_weights = task_weights_override
            else:
                eff_weights = vel_weights or getattr(ee_cfg, "task_weights", None)

            if eff_mode == "axis_free":
                # Exact geodesic rotation vector aligning current tool-Z to target tool-Z
                # (100% invariant to arbitrary target spin about tool-Z).
                z_cur = cur.rotation[:, 2]
                z_des = target.rotation[:, 2]
                cross = np.cross(z_cur, z_des)
                sin_th = float(np.linalg.norm(cross))
                cos_th = float(np.clip(np.dot(z_cur, z_des), -1.0, 1.0))
                if sin_th > 1e-9:
                    e_r = (math.atan2(sin_th, cos_th) / sin_th) * cross
                elif cos_th > 0.0:
                    e_r = np.zeros(3, dtype=float)
                else:
                    # 180-deg flip: choose any unit axis orthogonal to z_cur.
                    ref = np.array([1.0, 0.0, 0.0]) if abs(float(z_cur[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
                    ortho = np.cross(z_cur, ref)
                    e_r = (math.pi / float(np.linalg.norm(ortho))) * ortho
                if eff_weights is not None:
                    w = np.asarray(eff_weights, dtype=float).reshape(6)
                    e_p = e_p * (w[:3] > 0.0).astype(float)
                    e_r_tool = cur.rotation.T @ e_r
                    e_r_tool[0] *= 1.0 if w[3] > 0.0 else 0.0
                    e_r_tool[1] *= 1.0 if w[4] > 0.0 else 0.0
                    e_r_tool[2] = 0.0
                    e_r = cur.rotation @ e_r_tool
            elif eff_weights is not None:
                w = np.asarray(eff_weights, dtype=float).reshape(6)
                mask = (w > 0.0).astype(float)
                e_p = e_p * mask[:3]
                e_r = e_r * mask[3:]
            elif eff_mode == "position_only":
                e_r = np.zeros(3, dtype=float)
            elif eff_mode == "orientation_only":
                e_p = np.zeros(3, dtype=float)
            elif eff_mode == "position_yaw":
                yaw_err, _ = base_yaw_residual_and_jac(cur.rotation, target.rotation)
                e_r = np.array([0.0, 0.0, yaw_err], dtype=float)

            lin = spec.servo_pos_gain * e_p
            ang = spec.servo_ori_gain * e_r

            lin_norm = float(np.linalg.norm(lin))
            if lin_norm > spec.max_linear_speed_m_s and lin_norm > 0.0:
                lin = lin * (spec.max_linear_speed_m_s / lin_norm)

            ang_norm = float(np.linalg.norm(ang))
            if ang_norm > spec.max_angular_speed_rad_s and ang_norm > 0.0:
                ang = ang * (spec.max_angular_speed_rad_s / ang_norm)

            twists[ee_name] = Twist(
                linear_m_s=(float(lin[0]), float(lin[1]), float(lin[2])),
                angular_rad_s=(float(ang[0]), float(ang[1]), float(ang[2])),
                frame="base",
            )
        return twists

    def _to_actual_q(self, q_cmd: np.ndarray, cal: CalibrationProfile | None) -> np.ndarray:
        if cal is None:
            return q_cmd
        return cal.measured_to_actual_q(q_cmd, self.kinematics)

    def _project_repulsion_nullspace(
        self,
        q_eval: np.ndarray,
        ee_names: Sequence[str],
        dq_repel: np.ndarray,
        *,
        task_mode: str | Mapping[str, str] | None = None,
        task_weights: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
        tool_mounts: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
        frames_by_ee: Mapping[str, str] | None = None,
    ) -> np.ndarray:
        """Project collision repulsion gradient into exact active-task nullspace of commanded EEs."""
        kin = self.kinematics
        data = kin.get_data()
        pin.computeJointJacobians(kin.model, data, q_eval)
        pin.updateFramePlacements(kin.model, data)

        ee_set = set(ee_names)
        task_specs = self.velocity_ik._resolve_task_specs(tuple(ee_names), task_mode, task_weights)
        zero3 = np.zeros(3, dtype=float)
        dq_null = np.zeros(kin.nq, dtype=float)
        joint_scales = np.where(
            kin.prismatic_mask,
            max(1e-3, float(self.velocity_config.prismatic_scale_m)),
            1.0,
        )
        for group in kin.ee_groups:
            group_ees = [name for name in group if name in ee_set]
            if not group_ees:
                continue
            q_idx, v_idx = self.position_ik._group_joint_indices(tuple(group_ees))
            jac_blocks = []
            for name in group_ees:
                frame = "base" if frames_by_ee is None else frames_by_ee.get(name, "base")
                j_ee, _ = self.velocity_ik._build_ee_task_rows(
                    kin.model,
                    data,
                    kin.base_frame_id,
                    kin.ee_frame_ids[name],
                    v_idx,
                    base_is_moving=kin._base_is_moving,
                    base_is_identity_rot=kin._base_is_identity_rot,
                    twist=Twist((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), frame=frame),
                    lin=zero3,
                    ang=zero3,
                    spec=task_specs[name],
                    tool_mount=None if tool_mounts is None else tool_mounts.get(name),
                )
                jac_blocks.append(j_ee)
            jac = jac_blocks[0] if len(jac_blocks) == 1 else np.vstack(jac_blocks)
            if jac.shape[0] >= jac.shape[1]:
                continue
            js = joint_scales[q_idx]
            j_s = jac * js[None, :]
            _, s, vt = np.linalg.svd(j_s, full_matrices=False)
            j_norm = float(s[0]) if s.size > 0 else 0.0
            rank_tol = np.finfo(float).eps * max(j_s.shape) * j_norm
            row_space = vt[s > rank_tol]
            if row_space.shape[0] >= q_idx.size:
                continue
            g_sub = dq_repel[q_idx] / js
            g_null = g_sub - row_space.T @ (row_space @ g_sub)
            dq_null[q_idx] = js * g_null
        return dq_null

    def step_position(
        self,
        targets: Mapping[str, Any],
        *,
        q_measured: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        q_measured_driver: Sequence[float] | np.ndarray | Mapping[Any, float] | None = None,
        dt: float | None = None,
        calibration: CalibrationProfile | None = None,
        check_collision: bool = True,
        **solver_kwargs: Any,
    ) -> ControlCommand:
        """Solve position IK and apply stateful velocity/accel/jerk/step/limit clamping."""
        t0 = time.perf_counter()
        step_dt = self.control_spec.control_dt if dt is None else _validate_positive_finite(dt, "dt")
        q_ref = self._resolve_q_ref(q_measured, q_measured_driver)
        cal = self._resolve_calibration(calibration)
        q_seed = self.safety.q if q_ref is None else q_ref
        use_collision = bool(check_collision and self.collision_model is not None)

        if use_collision:
            planner = self.motion_planner
            orig_cal = planner.calibration
            planner.calibration = cal
            try:
                nat_res = planner.solve_natural_ik(
                    targets,
                    q_init=q_seed,
                    check_collision=True,
                    **solver_kwargs,
                )
            finally:
                planner.calibration = orig_cal
            ik_res = nat_res.ik_result or IKResult(
                success=nat_res.success,
                q=nat_res.q,
                joint_positions=nat_res.joint_positions,
                position_errors=nat_res.position_errors,
                orientation_errors=nat_res.orientation_errors,
                iterations=0,
                solve_time_s=nat_res.solve_time_s,
                message=nat_res.message,
            )
            ik_ok = nat_res.success and (not nat_res.in_collision) and np.isfinite(nat_res.q).all()
        else:
            if cal is not None:
                ik_res = self.position_ik.solve_calibrated(targets, cal, q_init=q_seed, **solver_kwargs)
            else:
                ik_res = self.position_ik.solve(targets, q_init=q_seed, **solver_kwargs)
            ik_ok = ik_res.success and np.isfinite(ik_res.q).all()

        if ik_ok:
            if use_collision and self.collision_model is not None:
                snap = (
                    self.safety.q.copy(),
                    self.safety.v.copy(),
                    self.safety.a.copy(),
                    self.safety.initialized,
                )
                q_base = (
                    self.safety.q.copy()
                    if q_ref is None
                    else np.clip(q_ref, self.safety.lower_limits, self.safety.upper_limits)
                )
                q_next, v_act, dq, clamped, reasons = self.safety.apply_position_target(
                    ik_res.q, step_dt, q_ref=q_ref
                )
                eff_margin = self.motion_planner.config.collision_margin_m
                q_base_act = self._to_actual_q(q_base, cal)
                q_next_act = self._to_actual_q(q_next, cal)
                seg_rep = self.collision_model.check_path(
                    [q_base_act, q_next_act],
                    margin=eff_margin,
                    max_step_rad=self.motion_planner.config.path_check_step_rad,
                    max_step_m=self.motion_planner.config.path_check_step_m,
                )
                if seg_rep.in_collision:
                    # Reject penetrating step and hold safely without entering the obstacle.
                    self.safety.q, self.safety.v, self.safety.a, self.safety.initialized = snap
                    q_hold, v_hold, dq_hold, _, hold_reasons = self.safety.hold_safe(step_dt, q_ref=q_ref)
                    if self.collision_model.check_path(
                        [q_base_act, self._to_actual_q(q_hold, cal)],
                        margin=eff_margin,
                        max_step_rad=self.motion_planner.config.path_check_step_rad,
                        max_step_m=self.motion_planner.config.path_check_step_m,
                    ).in_collision:
                        zeros = np.zeros(self.kinematics.nq, dtype=float)
                        self.safety.reset(q_base, zeros, zeros)
                        q_hold, v_hold, dq_hold = q_base.copy(), zeros, zeros
                    all_reasons = (
                        hold_reasons
                        if "collision_avoidance" in hold_reasons
                        else (*hold_reasons, "collision_avoidance")
                    )
                    return self._build_command(
                        mode=ControlMode.POSITION,
                        success=False,
                        q=q_hold,
                        qd=v_hold,
                        dq=dq_hold,
                        clamped=True,
                        clamp_reasons=all_reasons,
                        dt=step_dt,
                        solve_time_s=time.perf_counter() - t0,
                        message=(
                            f"position step blocked by collision "
                            f"(min_clearance={seg_rep.min_clearance_m * 1000.0:.2f}mm)"
                        ),
                        ik_result=ik_res,
                    )
            else:
                q_next, v_act, dq, clamped, reasons = self.safety.apply_position_target(
                    ik_res.q, step_dt, q_ref=q_ref
                )

            msg = ik_res.message if not clamped else f"{ik_res.message} (clamped: {', '.join(reasons)})"
            return self._build_command(
                mode=ControlMode.POSITION,
                success=True,
                q=q_next,
                qd=v_act,
                dq=dq,
                clamped=clamped,
                clamp_reasons=reasons,
                dt=step_dt,
                solve_time_s=time.perf_counter() - t0,
                message=msg,
                ik_result=ik_res,
            )

        q_next, v_act, dq, clamped, reasons = self.safety.hold_safe(step_dt, q_ref=q_ref)
        if use_collision and nat_res.in_collision and "collision_avoidance" not in reasons:
            reasons = (*reasons, "collision_avoidance")
            clamped = True
        return self._build_command(
            mode=ControlMode.POSITION,
            success=False,
            q=q_next,
            qd=v_act,
            dq=dq,
            clamped=clamped,
            clamp_reasons=reasons,
            dt=step_dt,
            solve_time_s=time.perf_counter() - t0,
            message=f"position IK failed: {ik_res.message}",
            ik_result=ik_res,
        )

    def step_velocity(
        self,
        *,
        twists: Mapping[str, Twist] | None = None,
        targets: Mapping[str, Any] | None = None,
        q_measured: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        q_measured_driver: Sequence[float] | np.ndarray | Mapping[Any, float] | None = None,
        dt: float | None = None,
        calibration: CalibrationProfile | None = None,
        check_collision: bool = True,
        **solver_kwargs: Any,
    ) -> ControlCommand:
        """Solve differential/velocity IK from Cartesian twists or pose-error servo targets."""
        t0 = time.perf_counter()
        if (twists is None) == (targets is None):
            raise ValueError("step_velocity requires exactly one of twists or targets")
        step_dt = self.control_spec.control_dt if dt is None else _validate_positive_finite(dt, "dt")
        q_ref = self._resolve_q_ref(q_measured, q_measured_driver)
        cal = self._resolve_calibration(calibration)
        q_cur = self.safety.q if q_ref is None else np.clip(q_ref, self.safety.lower_limits, self.safety.upper_limits)
        use_collision = bool(check_collision and self.collision_model is not None)

        cmd_twists = (
            twists
            if twists is not None
            else self._pose_error_twists(
                targets,
                q_cur,
                cal,
                task_mode_override=solver_kwargs.get("task_mode"),
                task_weights_override=solver_kwargs.get("task_weights"),
            )
        )
        q_eval = cal.measured_to_actual_q(q_cur, self.kinematics) if cal is not None else q_cur
        q_eval = np.clip(q_eval, self.kinematics.lower_limits, self.kinematics.upper_limits)
        pos_dict = self.kinematics.q_to_dict(q_eval)

        vel_kwargs = dict(solver_kwargs)
        has_acc_cfg = getattr(self.velocity_config, "max_joint_acc", None) is not None
        if (has_acc_cfg or "max_joint_acc" in vel_kwargs) and "prev_dq" not in vel_kwargs:
            vel_kwargs["prev_dq"] = self.kinematics.q_to_dict(self.safety.v)
            vel_kwargs.setdefault("dt", step_dt)

        tool_mounts: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        if cal is not None:
            tool_mounts = {
                ee: (arm.tool_translation, arm.mount_rotation())
                for ee, arm in cal.arms.items()
            }
            vel_kwargs.setdefault("tool_mounts", tool_mounts)

        vel_res = self.velocity_ik.solve(pos_dict, cmd_twists, **vel_kwargs)
        if vel_res.success:
            v_des = np.zeros(self.kinematics.nq, dtype=float)
            for jname, val in vel_res.joint_velocities_rad_s.items():
                if jname in self.kinematics.joint_q_indices:
                    v_des[self.kinematics.joint_q_indices[jname]] = float(val)
            if np.isfinite(v_des).all():
                collision_clamped = False
                if use_collision and self.collision_model is not None:
                    cm = self.collision_model
                    mcfg = self.motion_planner.config
                    eff_margin = mcfg.collision_margin_m
                    d_infl = max(eff_margin + 0.02, mcfg.clearance_influence_m)

                    # 1. Smooth nullspace collision repulsion (pushes elbows/links away from torso/obstacles).
                    dq_repel = cm.repulsion_gradient(
                        q_eval,
                        influence_distance_m=d_infl,
                        gain=mcfg.velocity_repulsion_gain,
                    )
                    if float(np.linalg.norm(dq_repel)) > 1e-8:
                        dq_repel_null = self._project_repulsion_nullspace(
                            q_eval,
                            tuple(cmd_twists.keys()),
                            dq_repel,
                            task_mode=solver_kwargs.get("task_mode"),
                            task_weights=solver_kwargs.get("task_weights"),
                            tool_mounts=tool_mounts,
                            frames_by_ee={k: tw.frame for k, tw in cmd_twists.items()},
                        )
                        max_repel = 0.5 * self.safety.max_velocities
                        v_des = v_des + np.clip(dq_repel_null, -max_repel, max_repel)

                    # 2. Hard-stop guard: remove velocity components moving deeper into collision boundaries.
                    guard_thresh = eff_margin + 0.02
                    active_jacs = cm.active_distance_jacobians(q_eval, threshold_m=guard_thresh)
                    if active_jacs:
                        for _ in range(4):
                            changed = False
                            for pair, j_dist in active_jacs:
                                j_norm2 = float(np.dot(j_dist, j_dist))
                                if j_norm2 <= 1e-12:
                                    continue
                                if pair.distance_m <= eff_margin:
                                    # At or inside margin: disallow any inward motion (J_d @ v < 0).
                                    min_rate = 0.0
                                else:
                                    # Near margin: prevent single-step penetration past eff_margin.
                                    min_rate = -(pair.distance_m - eff_margin) / step_dt
                                rate = float(np.dot(j_dist, v_des))
                                if rate < min_rate - 1e-12:
                                    v_des = v_des + ((min_rate - rate) / j_norm2) * j_dist
                                    collision_clamped = True
                                    changed = True
                            if not changed:
                                break

                    # 3. Verify swept step [q_cur, q_next] doesn't penetrate margin; scale back if needed.
                    snap = (
                        self.safety.q.copy(),
                        self.safety.v.copy(),
                        self.safety.a.copy(),
                        self.safety.initialized,
                    )
                    q_next, v_act, dq, clamped, reasons = self.safety.apply_velocity_target(
                        v_des, step_dt, q_ref=q_ref
                    )
                    q_next_act = self._to_actual_q(q_next, cal)
                    cur_clear = cm.min_clearance(q_eval)
                    seg_rep = cm.check_path(
                        [q_eval, q_next_act],
                        margin=eff_margin,
                        max_step_rad=mcfg.path_check_step_rad,
                        max_step_m=mcfg.path_check_step_m,
                    )
                    if seg_rep.in_collision and not (
                        cur_clear < eff_margin and cm.min_clearance(q_next_act) > cur_clear + 1e-6
                    ):
                        collision_clamped = True
                        found_safe = False
                        for scale_try in (0.5, 0.25, 0.0):
                            self.safety.q, self.safety.v, self.safety.a, self.safety.initialized = snap
                            q_try, v_try, dq_try, cl_try, rs_try = self.safety.apply_velocity_target(
                                v_des * scale_try, step_dt, q_ref=q_ref
                            )
                            q_try_act = self._to_actual_q(q_try, cal)
                            if not cm.check_path(
                                [q_eval, q_try_act],
                                margin=eff_margin,
                                max_step_rad=mcfg.path_check_step_rad,
                                max_step_m=mcfg.path_check_step_m,
                            ).in_collision:
                                q_next, v_act, dq, clamped, reasons = q_try, v_try, dq_try, cl_try, rs_try
                                found_safe = True
                                break
                        if not found_safe:
                            zeros = np.zeros(self.kinematics.nq, dtype=float)
                            self.safety.reset(q_cur, zeros, zeros)
                            q_next, v_act, dq = q_cur.copy(), zeros, zeros
                            clamped = True
                            reasons = ()

                    if collision_clamped:
                        clamped = True
                        if "collision_avoidance" not in reasons:
                            reasons = (*reasons, "collision_avoidance")
                else:
                    q_next, v_act, dq, clamped, reasons = self.safety.apply_velocity_target(
                        v_des, step_dt, q_ref=q_ref
                    )
                msg = vel_res.message if not clamped else f"{vel_res.message} (clamped: {', '.join(reasons)})"
                return self._build_command(
                    mode=ControlMode.VELOCITY,
                    success=True,
                    q=q_next,
                    qd=v_act,
                    dq=dq,
                    clamped=clamped,
                    clamp_reasons=reasons,
                    dt=step_dt,
                    solve_time_s=time.perf_counter() - t0,
                    message=msg,
                    velocity_result=vel_res,
                )

        q_next, v_act, dq, clamped, reasons = self.safety.hold_safe(step_dt, q_ref=q_ref)
        if (
            use_collision
            and self.collision_model is not None
            and self.collision_model.check(
                q_eval, margin=self.motion_planner.config.collision_margin_m
            ).in_collision
            and "collision_avoidance" not in reasons
        ):
            reasons = (*reasons, "collision_avoidance")
            clamped = True
        return self._build_command(
            mode=ControlMode.VELOCITY,
            success=False,
            q=q_next,
            qd=v_act,
            dq=dq,
            clamped=clamped,
            clamp_reasons=reasons,
            dt=step_dt,
            solve_time_s=time.perf_counter() - t0,
            message=f"velocity IK failed: {vel_res.message}",
            velocity_result=vel_res,
        )

    def step_delta_position(
        self,
        *,
        targets: Mapping[str, Any] | None = None,
        twists: Mapping[str, Twist] | None = None,
        q_measured: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        q_measured_driver: Sequence[float] | np.ndarray | Mapping[Any, float] | None = None,
        dt: float | None = None,
        calibration: CalibrationProfile | None = None,
        check_collision: bool = True,
        **solver_kwargs: Any,
    ) -> ControlCommand:
        """Compute bounded incremental joint deltas dq for streaming / teleop controllers."""
        t0 = time.perf_counter()
        if (targets is None) == (twists is None):
            raise ValueError("step_delta_position requires exactly one of targets or twists")
        step_dt = self.control_spec.control_dt if dt is None else _validate_positive_finite(dt, "dt")

        if targets is not None:
            base = self.step_position(
                targets,
                q_measured=q_measured,
                q_measured_driver=q_measured_driver,
                dt=step_dt,
                calibration=calibration,
                check_collision=check_collision,
                **solver_kwargs,
            )
            return self._build_command(
                mode=ControlMode.DELTA_POSITION,
                success=base.success,
                q=base.q,
                qd=base.qd,
                dq=base.dq,
                clamped=base.clamped,
                clamp_reasons=base.clamp_reasons,
                dt=step_dt,
                solve_time_s=time.perf_counter() - t0,
                message=base.message,
                ik_result=base.ik_result,
            )

        base_v = self.step_velocity(
            twists=twists,
            q_measured=q_measured,
            q_measured_driver=q_measured_driver,
            dt=step_dt,
            calibration=calibration,
            check_collision=check_collision,
            **solver_kwargs,
        )
        return self._build_command(
            mode=ControlMode.DELTA_POSITION,
            success=base_v.success,
            q=base_v.q,
            qd=base_v.qd,
            dq=base_v.dq,
            clamped=base_v.clamped,
            clamp_reasons=base_v.clamp_reasons,
            dt=step_dt,
            solve_time_s=time.perf_counter() - t0,
            message=base_v.message,
            velocity_result=base_v.velocity_result,
        )

    def plan_trajectory(
        self,
        waypoints: Sequence[Mapping[str, Any]],
        *,
        q_start: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        q_start_driver: Sequence[float] | np.ndarray | Mapping[Any, float] | None = None,
        dt: float | None = None,
        calibration: CalibrationProfile | None = None,
        profile: str = "quintic",
        check_collision: bool = True,
        **solver_kwargs: Any,
    ) -> ControlCommand:
        """Generate a dynamically feasible smooth joint trajectory from Cartesian waypoints."""
        t0 = time.perf_counter()
        if not waypoints:
            raise ValueError("waypoints must be a non-empty sequence of target mappings")
        if profile not in ("quintic", "trapezoidal"):
            raise ValueError(f"trajectory profile must be 'quintic' or 'trapezoidal', got {profile!r}")

        step_dt = self.control_spec.control_dt if dt is None else _validate_positive_finite(dt, "dt")
        q_ref = self._resolve_q_ref(q_start, q_start_driver)
        cal = self._resolve_calibration(calibration)

        if q_ref is not None:
            tol = self.control_spec.limit_tolerance
            if np.any(q_ref < self.safety.lower_limits - tol) or np.any(q_ref > self.safety.upper_limits + tol):
                raise ValueError("q_start is outside hard joint limits beyond limit_tolerance")
            q_curr = np.clip(q_ref, self.safety.lower_limits, self.safety.upper_limits)
        else:
            q_curr = self.safety.q.copy()

        # Collision-aware trajectory planning via NaturalMotionPlanner (auto-detour + C2 minimum-jerk).
        if check_collision and self.collision_model is not None:
            planner = self.motion_planner
            orig_cal = planner.calibration
            planner.calibration = cal
            eff_max_vel = np.minimum(self.safety.max_velocities, self.safety.max_steps / step_dt)
            eff_max_acc = self.safety.max_accelerations
            eff_max_jerk = (
                self.safety.max_jerks if np.all(np.isfinite(self.safety.max_jerks)) else None
            )
            try:
                plan = planner.plan_motion(
                    q_curr,
                    waypoints,
                    dt=step_dt,
                    check_collision=True,
                    max_vel=eff_max_vel,
                    max_acc=eff_max_acc,
                    max_jerk=eff_max_jerk,
                    **solver_kwargs,
                )
            finally:
                planner.calibration = orig_cal

            zeros = np.zeros(self.kinematics.nq, dtype=float)
            last_ik = plan.ik_results[-1].ik_result if plan.ik_results else None
            if not plan.success or not plan.points:
                return self._build_command(
                    mode=ControlMode.TRAJECTORY,
                    success=False,
                    q=q_curr,
                    qd=zeros,
                    dq=zeros,
                    clamped=False,
                    clamp_reasons=("collision_avoidance",),
                    dt=step_dt,
                    solve_time_s=time.perf_counter() - t0,
                    message=plan.message,
                    ik_result=last_ik,
                )
            q_final = plan.points[-1].q.copy()
            self.safety.reset(q_final, zeros, zeros)
            return self._build_command(
                mode=ControlMode.TRAJECTORY,
                success=True,
                q=q_final,
                qd=zeros,
                dq=q_final - q_curr,
                clamped=False,
                clamp_reasons=(),
                dt=step_dt,
                solve_time_s=time.perf_counter() - t0,
                message=plan.message,
                trajectory=plan.points,
                ik_result=last_ik,
            )

        q_knots: list[np.ndarray] = [q_curr.copy()]
        last_ik: IKResult | None = None
        for idx, wp in enumerate(waypoints):
            if cal is not None:
                res = self.position_ik.solve_calibrated(wp, cal, q_init=q_curr, **solver_kwargs)
            else:
                res = self.position_ik.solve(wp, q_init=q_curr, **solver_kwargs)
            last_ik = res
            if not res.success or not np.isfinite(res.q).all():
                return self._build_command(
                    mode=ControlMode.TRAJECTORY,
                    success=False,
                    q=q_knots[0],
                    qd=np.zeros(self.kinematics.nq, dtype=float),
                    dq=np.zeros(self.kinematics.nq, dtype=float),
                    clamped=False,
                    clamp_reasons=(),
                    dt=step_dt,
                    solve_time_s=time.perf_counter() - t0,
                    message=f"waypoint {idx} IK failed: {res.message}",
                    ik_result=res,
                )
            q_wp = res.q.copy()
            if np.any(self.kinematics.continuous_mask):
                for j in np.flatnonzero(self.kinematics.continuous_mask):
                    q_wp[j] = q_curr[j] + math.remainder(q_wp[j] - q_curr[j], math.tau)
            q_wp = np.clip(q_wp, self.safety.lower_limits, self.safety.upper_limits)
            q_knots.append(q_wp)
            q_curr = q_wp

        eff_max_vel = np.minimum(self.safety.max_velocities, self.safety.max_steps / step_dt)
        eff_max_acc = self.safety.max_accelerations
        eff_max_jerk = self.safety.max_jerks

        points: list[TrajectoryPoint] = []
        t_accum = 0.0

        def _append_point(t_val: float, q_v: np.ndarray, qd_v: np.ndarray, qdd_v: np.ndarray) -> None:
            q_safe = np.clip(q_v, self.safety.lower_limits, self.safety.upper_limits)
            pos_d = self.kinematics.q_to_dict(q_safe)
            vel_d = self.kinematics.q_to_dict(qd_v)
            acc_d = self.kinematics.q_to_dict(qdd_v)
            drv_p = self.mapping.urdf_to_driver_positions(q_safe)
            drv_v = self.mapping.urdf_to_driver_velocities(qd_v)
            drv_a = self.mapping.urdf_to_driver_rates(qdd_v)
            _, by_name, by_motor, drv_groups = self.mapping.format_driver_payload(drv_p)
            points.append(
                TrajectoryPoint(
                    time_s=float(t_val),
                    q=q_safe.copy(),
                    qd=qd_v.copy(),
                    qdd=qdd_v.copy(),
                    joint_positions=pos_d,
                    joint_velocities=vel_d,
                    joint_accelerations=acc_d,
                    driver_positions=drv_p,
                    driver_velocities=drv_v,
                    driver_accelerations=drv_a,
                    driver_by_name=by_name,
                    driver_by_motor_id=by_motor,
                    driver_groups=drv_groups,
                )
            )

        zeros = np.zeros(self.kinematics.nq, dtype=float)
        _append_point(0.0, q_knots[0], zeros, zeros)

        for seg_idx in range(len(q_knots) - 1):
            q0 = q_knots[seg_idx]
            q1 = q_knots[seg_idx + 1]
            delta = q1 - q0
            if profile == "quintic":
                dur = _segment_timing_quintic(delta, eff_max_vel, eff_max_acc, eff_max_jerk, step_dt)
                t_accel = 0.0
            else:
                dur, t_accel = _segment_timing_trapezoidal(delta, eff_max_vel, eff_max_acc, step_dt)

            if dur <= 0.0:
                continue

            # Round segment duration up to an integer multiple of step_dt so every sample
            # lies on an exact uniform dt grid without exceeding vel/acc/jerk limits.
            n_steps = max(1, int(math.ceil(dur / step_dt - 1e-12)))
            seg_dur = n_steps * step_dt
            if profile == "trapezoidal" and seg_dur > dur:
                t_accel *= seg_dur / dur

            for step_i in range(1, n_steps + 1):
                t_local = step_i * step_dt
                if profile == "quintic":
                    s, ds, dds = _eval_quintic_phase(t_local, seg_dur)
                else:
                    s, ds, dds = _eval_trapezoidal_phase(t_local, seg_dur, t_accel)
                q_t = q0 + s * delta
                qd_t = ds * delta
                qdd_t = dds * delta
                if step_i == n_steps:
                    q_t = q1.copy()
                    qd_t = zeros.copy()
                    qdd_t = zeros.copy()
                _append_point(t_accum + t_local, q_t, qd_t, qdd_t)
            t_accum += seg_dur

        q_final = points[-1].q.copy()
        self.safety.reset(q_final, zeros, zeros)
        return self._build_command(
            mode=ControlMode.TRAJECTORY,
            success=True,
            q=q_final,
            qd=zeros,
            dq=q_final - q_knots[0],
            clamped=False,
            clamp_reasons=(),
            dt=step_dt,
            solve_time_s=time.perf_counter() - t0,
            message=f"planned {len(points)} trajectory points ({t_accum:.3f}s, {profile})",
            trajectory=tuple(points),
            ik_result=last_ik,
        )

    def step(
        self,
        *,
        targets: Mapping[str, Any] | None = None,
        twists: Mapping[str, Twist] | None = None,
        waypoints: Sequence[Mapping[str, Any]] | None = None,
        mode: ControlMode | str | None = None,
        q_measured: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        q_measured_driver: Sequence[float] | np.ndarray | Mapping[Any, float] | None = None,
        dt: float | None = None,
        calibration: CalibrationProfile | None = None,
        trajectory_profile: str = "quintic",
        check_collision: bool = True,
        **solver_kwargs: Any,
    ) -> ControlCommand:
        """Execute one control cycle in the requested (or default) ControlMode."""
        active_mode = self.control_spec.default_mode if mode is None else ControlMode.coerce(mode)
        if active_mode == ControlMode.POSITION:
            if targets is None:
                raise ValueError("ControlMode.POSITION requires targets")
            return self.step_position(
                targets,
                q_measured=q_measured,
                q_measured_driver=q_measured_driver,
                dt=dt,
                calibration=calibration,
                check_collision=check_collision,
                **solver_kwargs,
            )
        if active_mode == ControlMode.VELOCITY:
            return self.step_velocity(
                twists=twists,
                targets=targets,
                q_measured=q_measured,
                q_measured_driver=q_measured_driver,
                dt=dt,
                calibration=calibration,
                check_collision=check_collision,
                **solver_kwargs,
            )
        if active_mode == ControlMode.DELTA_POSITION:
            return self.step_delta_position(
                targets=targets,
                twists=twists,
                q_measured=q_measured,
                q_measured_driver=q_measured_driver,
                dt=dt,
                calibration=calibration,
                check_collision=check_collision,
                **solver_kwargs,
            )
        if active_mode == ControlMode.TRAJECTORY:
            if waypoints is None:
                if targets is None:
                    raise ValueError("ControlMode.TRAJECTORY requires waypoints (or targets)")
                waypoints = [targets]
            return self.plan_trajectory(
                waypoints,
                q_start=q_measured,
                q_start_driver=q_measured_driver,
                dt=dt,
                calibration=calibration,
                profile=trajectory_profile,
                check_collision=check_collision,
                **solver_kwargs,
            )
        raise ValueError(f"Unsupported control mode: {active_mode}")
