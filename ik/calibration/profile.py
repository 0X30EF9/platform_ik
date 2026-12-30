"""Gauge-fixed 6D kinematic calibration profiles for arbitrary Pinocchio robots.

Each calibrated end-effector carries:
- per-joint encoder zero offsets ``b`` (radians), with gauge-fixed collinear
  wrist joints locked to ``0.0`` to preserve full-rank identifiability;
- an effective rigid tool mount transform ``T_mount = (exp(w), t)`` in the
  nominal end-effector frame (meters and SO(3) rotation vector in radians).

Physical forward kinematics is:
    T_base_phys(q_meas) = T_base_nom(q_meas + b) @ T_mount

Accordingly, to place the physical TCP at ``T_desired``:
    T_nom_target = T_desired @ T_mount^{-1}
    q_cmd        = q_nom - b
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pinocchio as pin

from ..kinematics import RobotKinematics
from ..types import Pose


PROFILE_VERSION = 1
PROFILE_LAYOUT = "joint_offsets[rad],tool_translation[m],tool_rotvec[rad];gauge_fixed"


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def payload_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


@dataclass(frozen=True)
class CalibrationBounds:
    """Physical admissibility limits for calibrated offsets."""

    max_joint_offset_rad: float = math.radians(3.0)
    max_tool_translation_m: float = 0.030
    max_tool_rotation_rad: float = math.radians(5.0)

    def __post_init__(self) -> None:
        for name in ("max_joint_offset_rad", "max_tool_translation_m", "max_tool_rotation_rad"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True)
class ArmCalibration:
    """Effective joint zero-offsets and 6D rigid tool mount for one end-effector."""

    ee_name: str
    joint_names: tuple[str, ...]
    joint_offsets: np.ndarray
    tool_translation: np.ndarray
    tool_rotvec: np.ndarray
    fixed_joint_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.ee_name:
            raise ValueError("ee_name must be non-empty")
        jnames = tuple(str(name) for name in self.joint_names)
        if not jnames or len(set(jnames)) != len(jnames):
            raise ValueError("joint_names must be non-empty and unique")
        b = np.array(self.joint_offsets, dtype=float, copy=True)
        t = np.array(self.tool_translation, dtype=float, copy=True)
        w = np.array(self.tool_rotvec, dtype=float, copy=True)
        if b.shape != (len(jnames),) or not np.all(np.isfinite(b)):
            raise ValueError(f"joint_offsets must have shape ({len(jnames)},) and be finite")
        if t.shape != (3,) or not np.all(np.isfinite(t)):
            raise ValueError("tool_translation must have shape (3,) and be finite")
        if w.shape != (3,) or not np.all(np.isfinite(w)):
            raise ValueError("tool_rotvec must have shape (3,) and be finite")
        fixed = tuple(sorted(set(int(i) for i in self.fixed_joint_indices)))
        for idx in fixed:
            if idx < 0 or idx >= len(jnames):
                raise ValueError(f"fixed_joint_indices entry {idx} out of range for {len(jnames)} joints")
            if abs(float(b[idx])) > 1e-12:
                raise ValueError(f"Gauge-fixed joint index {idx} ({jnames[idx]}) must have zero offset")
            b[idx] = 0.0
        b.setflags(write=False)
        t.setflags(write=False)
        w.setflags(write=False)
        object.__setattr__(self, "joint_names", jnames)
        object.__setattr__(self, "joint_offsets", b)
        object.__setattr__(self, "tool_translation", t)
        object.__setattr__(self, "tool_rotvec", w)
        object.__setattr__(self, "fixed_joint_indices", fixed)

    def mount_rotation(self) -> np.ndarray:
        return np.asarray(pin.exp3(self.tool_rotvec), dtype=float)

    def mount_pose(self) -> Pose:
        return Pose(position=self.tool_translation.copy(), rotation=self.mount_rotation())

    def admissible(self, bounds: CalibrationBounds | None = None) -> bool:
        b = bounds or CalibrationBounds()
        max_b = float(np.max(np.abs(self.joint_offsets))) if self.joint_offsets.size else 0.0
        t_norm = float(np.linalg.norm(self.tool_translation))
        w_norm = float(np.linalg.norm(self.tool_rotvec))
        return bool(
            max_b <= b.max_joint_offset_rad
            and t_norm <= b.max_tool_translation_m
            and w_norm <= b.max_tool_rotation_rad
        )

    def forward_physical_pose(self, nominal_pose: Pose) -> Pose:
        """Map nominal EE pose to physical TCP pose: T_phys = T_nom @ T_mount."""
        r_mount = self.mount_rotation()
        r_phys = nominal_pose.rotation @ r_mount
        p_phys = nominal_pose.position + nominal_pose.rotation @ self.tool_translation
        return Pose(position=p_phys, rotation=r_phys)

    def compensate_target_pose(self, desired_physical_pose: Pose) -> Pose:
        """Map desired physical TCP pose to nominal IK target: T_nom = T_des @ T_mount^{-1}."""
        r_mount = self.mount_rotation()
        r_nom = desired_physical_pose.rotation @ r_mount.T
        p_nom = desired_physical_pose.position - r_nom @ self.tool_translation
        return Pose(position=p_nom, rotation=r_nom)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ee_name": self.ee_name,
            "joint_names": list(self.joint_names),
            "joint_offsets": [float(x) for x in self.joint_offsets],
            "tool_translation": [float(x) for x in self.tool_translation],
            "tool_rotvec": [float(x) for x in self.tool_rotvec],
            "fixed_joint_indices": list(self.fixed_joint_indices),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArmCalibration:
        return cls(
            ee_name=str(data["ee_name"]),
            joint_names=tuple(data["joint_names"]),
            joint_offsets=np.asarray(data["joint_offsets"], dtype=float),
            tool_translation=np.asarray(data["tool_translation"], dtype=float),
            tool_rotvec=np.asarray(data["tool_rotvec"], dtype=float),
            fixed_joint_indices=tuple(data.get("fixed_joint_indices", ())),
        )


@dataclass(frozen=True)
class CalibrationProfile:
    """Integrity-checked, frozen multi-arm kinematic calibration profile."""

    robot_name: str
    config_fingerprint: str
    arms: Mapping[str, ArmCalibration]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.robot_name:
            raise ValueError("robot_name must be non-empty")
        if not self.config_fingerprint:
            raise ValueError("config_fingerprint must be non-empty")
        if not self.arms:
            raise ValueError("CalibrationProfile requires at least one calibrated end-effector")
        arm_map: dict[str, ArmCalibration] = {}
        for key, arm in self.arms.items():
            if not isinstance(arm, ArmCalibration):
                raise TypeError("arms values must be ArmCalibration instances")
            if key != arm.ee_name:
                raise ValueError(f"arms key '{key}' does not match arm.ee_name '{arm.ee_name}'")
            arm_map[key] = arm
        object.__setattr__(self, "arms", arm_map)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def admissible(self, bounds: CalibrationBounds | None = None) -> bool:
        return all(arm.admissible(bounds) for arm in self.arms.values())

    def joint_offset_vector(self, kinematics: RobotKinematics) -> np.ndarray:
        """Assemble full active-joint offset vector matching ``kinematics.active_joint_names``."""
        index_by_name = {name: i for i, name in enumerate(kinematics.active_joint_names)}
        offsets = np.zeros(kinematics.nq, dtype=float)
        assigned: dict[int, float] = {}
        for arm in self.arms.values():
            for jname, bias in zip(arm.joint_names, arm.joint_offsets):
                if jname not in index_by_name:
                    raise ValueError(f"Calibrated joint '{jname}' not found in kinematics active joints")
                idx = index_by_name[jname]
                val = float(bias)
                if idx in assigned and abs(assigned[idx] - val) > 1e-9:
                    raise ValueError(
                        f"Conflicting joint offset for shared joint '{jname}': {assigned[idx]} vs {val}"
                    )
                assigned[idx] = val
                offsets[idx] = val
        return offsets

    def measured_to_actual_q(
        self,
        q_measured: Sequence[float] | np.ndarray,
        kinematics: RobotKinematics,
    ) -> np.ndarray:
        """Convert encoder readings ``q_measured`` into actual physical joint angles ``q + b``."""
        q = np.asarray(q_measured, dtype=float)
        if q.shape != (kinematics.nq,):
            raise ValueError(f"Expected q of length {kinematics.nq}, got shape {q.shape}")
        return q + self.joint_offset_vector(kinematics)

    def actual_to_command_q(
        self,
        q_actual: Sequence[float] | np.ndarray,
        kinematics: RobotKinematics,
    ) -> np.ndarray:
        """Convert desired physical joint angles ``q_actual`` into motor commands ``q - b``."""
        q = np.asarray(q_actual, dtype=float)
        if q.shape != (kinematics.nq,):
            raise ValueError(f"Expected q of length {kinematics.nq}, got shape {q.shape}")
        return q - self.joint_offset_vector(kinematics)

    def compensate_targets(self, targets: Mapping[str, Pose]) -> dict[str, Pose]:
        """Compensate desired physical target poses into nominal EE poses for IK."""
        compensated: dict[str, Pose] = {}
        for ee_name, raw_pose in targets.items():
            pose = Pose.from_any(raw_pose)
            arm = self.arms.get(ee_name)
            compensated[ee_name] = arm.compensate_target_pose(pose) if arm is not None else pose
        return compensated

    def forward_physical_kinematics(
        self,
        q_measured: Sequence[float] | np.ndarray,
        kinematics: RobotKinematics,
        ee_names: Sequence[str] | None = None,
    ) -> dict[str, Pose]:
        """Compute physical TCP poses from raw encoder measurements ``q_measured``."""
        q_actual = self.measured_to_actual_q(q_measured, kinematics)
        nominal = kinematics.forward_kinematics(q_actual, ee_names=ee_names)
        physical: dict[str, Pose] = {}
        for ee_name, nom_pose in nominal.items():
            arm = self.arms.get(ee_name)
            physical[ee_name] = arm.forward_physical_pose(nom_pose) if arm is not None else nom_pose
        return physical

    def to_payload(self) -> dict[str, Any]:
        return {
            "version": PROFILE_VERSION,
            "layout": PROFILE_LAYOUT,
            "robot_name": self.robot_name,
            "config_fingerprint": self.config_fingerprint,
            "arms": {name: arm.to_dict() for name, arm in sorted(self.arms.items())},
            "metadata": dict(self.metadata),
        }

    def save(self, path: str | Path, *, bounds: CalibrationBounds | None = None) -> Path:
        if not self.admissible(bounds):
            raise ValueError("Refusing to freeze inadmissible CalibrationProfile")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_payload()
        envelope = {"payload": payload, "sha256": payload_sha256(payload)}
        target.write_text(json.dumps(envelope, indent=2, sort_keys=True), encoding="utf-8")
        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        robot_name: str | None = None,
        kinematics: RobotKinematics | None = None,
        bounds: CalibrationBounds | None = None,
    ) -> CalibrationProfile:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping) or "payload" not in raw or "sha256" not in raw:
            raise ValueError("Invalid calibration profile envelope")
        payload = raw["payload"]
        if payload_sha256(payload) != raw["sha256"]:
            raise ValueError("Calibration profile SHA-256 checksum mismatch")
        if payload.get("version") != PROFILE_VERSION or payload.get("layout") != PROFILE_LAYOUT:
            raise ValueError("Unsupported calibration profile version or layout")
        if robot_name is not None and payload.get("robot_name") != robot_name:
            raise ValueError(
                f"Calibration profile robot mismatch: expected '{robot_name}', got '{payload.get('robot_name')}'"
            )
        if kinematics is not None and payload.get("config_fingerprint") != kinematics.config_fingerprint():
            raise ValueError(
                "Calibration profile kinematics fingerprint mismatch; re-calibrate for this URDF/config"
            )
        arms = {
            name: ArmCalibration.from_dict(arm_dict)
            for name, arm_dict in payload["arms"].items()
        }
        profile = cls(
            robot_name=str(payload["robot_name"]),
            config_fingerprint=str(payload["config_fingerprint"]),
            arms=arms,
            metadata=payload.get("metadata", {}),
        )
        if not profile.admissible(bounds):
            raise ValueError("Loaded calibration profile exceeds physical admissibility bounds")
        return profile
