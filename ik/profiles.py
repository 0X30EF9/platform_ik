"""Robot profile bundles, URDF inference, preset builders, and JSON persistence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .calibration.profile import CalibrationProfile
from .config import EndEffectorConfig, LineTrackingConfig, PositionIKConfig, RobotConfig, VelocityIKConfig
from .control import ControlMode, RobotControlSpec, UniversalIKController
from .kinematics import RobotKinematics
from .types import Pose

if TYPE_CHECKING:
    from .collision import CollisionModel
    from .motion import NaturalMotionConfig


PROFILE_SCHEMA_VERSION = 1


def _serialize_robot_config(config: RobotConfig, *, base_dir: Path | None = None) -> dict[str, Any]:
    urdf_str: str
    if base_dir is not None:
        try:
            urdf_str = os.path.relpath(config.urdf_path.resolve(), base_dir.resolve())
        except ValueError:
            urdf_str = str(config.urdf_path)
    else:
        urdf_str = str(config.urdf_path)

    ees_payload: list[dict[str, Any]] = []
    for ee in config.end_effectors:
        item: dict[str, Any] = {
            "name": ee.name,
            "frame_name": ee.frame_name,
        }
        if ee.parent_joint is not None:
            item["parent_joint"] = ee.parent_joint
        if ee.tool_offset is not None:
            item["tool_offset"] = {
                "pos": [float(x) for x in ee.tool_offset.position],
                "quat": [float(x) for x in ee.tool_offset.to_quat()],
            }
        if ee.active_joints is not None:
            item["active_joints"] = list(ee.active_joints)
        task_mode = getattr(ee, "task_mode", "pose")
        if task_mode != "pose":
            item["task_mode"] = task_mode
        task_weights = getattr(ee, "task_weights", None)
        if task_weights is not None:
            item["task_weights"] = [float(x) for x in task_weights]
        ees_payload.append(item)

    return {
        "urdf_path": urdf_str,
        "base_frame": config.base_frame,
        "end_effectors": ees_payload,
        "locked_joint_positions": {k: float(v) for k, v in config.locked_joint_positions.items()},
        "nominal_positions": {k: float(v) for k, v in config.nominal_positions.items()},
    }


def _serialize_position_config(config: PositionIKConfig) -> dict[str, Any]:
    raw = asdict(config)
    if raw.get("cache_dir") is not None:
        raw["cache_dir"] = str(raw["cache_dir"])
    if raw.get("task_weights") is not None:
        raw["task_weights"] = [float(x) for x in raw["task_weights"]]
    return raw


def _deserialize_position_config(data: Mapping[str, Any] | None) -> PositionIKConfig:
    if not data:
        return PositionIKConfig()
    valid_names = {f.name for f in fields(PositionIKConfig)}
    kwargs: dict[str, Any] = {}
    for key, val in data.items():
        if key not in valid_names:
            continue
        if key == "task_weights" and val is not None:
            kwargs[key] = tuple(float(x) for x in val)
        else:
            kwargs[key] = val
    return PositionIKConfig(**kwargs)


def _serialize_velocity_config(config: VelocityIKConfig) -> dict[str, Any]:
    raw = asdict(config)
    if raw.get("task_weights") is not None:
        raw["task_weights"] = [float(x) for x in raw["task_weights"]]
    if isinstance(raw.get("max_joint_acc"), Mapping):
        raw["max_joint_acc"] = {str(k): float(v) for k, v in raw["max_joint_acc"].items()}
    return raw


def _deserialize_velocity_config(data: Mapping[str, Any] | None) -> VelocityIKConfig:
    if not data:
        return VelocityIKConfig()
    valid_names = {f.name for f in fields(VelocityIKConfig)}
    kwargs: dict[str, Any] = {}
    for key, val in data.items():
        if key not in valid_names:
            continue
        if key == "task_weights" and val is not None:
            kwargs[key] = tuple(float(x) for x in val)
        else:
            kwargs[key] = val
    return VelocityIKConfig(**kwargs)


@dataclass(frozen=True)
class RobotProfile:
    """Complete, self-contained robot IK & control adaptation profile."""

    name: str
    morphology: str
    robot_config: RobotConfig
    position_config: PositionIKConfig = field(default_factory=PositionIKConfig)
    velocity_config: VelocityIKConfig = field(default_factory=VelocityIKConfig)
    control_spec: RobotControlSpec = field(default_factory=RobotControlSpec)
    task_mode: str = "pose"
    task_modes: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("RobotProfile requires a non-empty name")
        if not self.morphology:
            raise ValueError("RobotProfile requires a non-empty morphology")
        resolved_modes = (
            {str(k): str(v) for k, v in self.task_modes.items()}
            if self.task_modes
            else {ee.name: getattr(ee, "task_mode", self.task_mode) for ee in self.robot_config.end_effectors}
        )
        object.__setattr__(self, "task_modes", resolved_modes)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def build_collision_model(
        self,
        *,
        kinematics: RobotKinematics | None = None,
        **kwargs: Any,
    ) -> CollisionModel:
        """Build a CollisionModel for this profile's URDF and kinematics."""
        from .collision import CollisionModel

        kin = kinematics or RobotKinematics(self.robot_config, strict_urdf_check=False)
        return CollisionModel.from_kinematics(
            kin,
            urdf_path=self.robot_config.urdf_path,
            **kwargs,
        )

    def create_controller(
        self,
        *,
        calibration: CalibrationProfile | None = None,
        kinematics: RobotKinematics | None = None,
        line_config: LineTrackingConfig | None = None,
        collision_model: CollisionModel | None = None,
        motion_config: NaturalMotionConfig | None = None,
    ) -> UniversalIKController:
        """Instantiate a ready-to-run UniversalIKController from this profile."""
        return UniversalIKController(
            self.robot_config,
            position_config=self.position_config,
            velocity_config=self.velocity_config,
            line_config=line_config,
            control_spec=self.control_spec,
            calibration=calibration,
            kinematics=kinematics,
            collision_model=collision_model,
            motion_config=motion_config,
        )

    def to_dict(self, *, base_dir: Path | None = None) -> dict[str, Any]:
        return {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "name": self.name,
            "morphology": self.morphology,
            "task_mode": self.task_mode,
            "task_modes": dict(self.task_modes),
            "robot_config": _serialize_robot_config(self.robot_config, base_dir=base_dir),
            "position_config": _serialize_position_config(self.position_config),
            "velocity_config": _serialize_velocity_config(self.velocity_config),
            "control_spec": self.control_spec.to_dict(),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, base_dir: Path | None = None) -> RobotProfile:
        version = data.get("schema_version", PROFILE_SCHEMA_VERSION)
        if version != PROFILE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported RobotProfile schema_version: {version}")
        robot_cfg = RobotConfig.from_dict(data["robot_config"], base_dir=base_dir)
        pos_cfg = _deserialize_position_config(data.get("position_config"))
        vel_cfg = _deserialize_velocity_config(data.get("velocity_config"))
        ctrl_spec = (
            RobotControlSpec.from_dict(data["control_spec"])
            if data.get("control_spec") is not None
            else RobotControlSpec()
        )
        return cls(
            name=str(data["name"]),
            morphology=str(data.get("morphology", "custom")),
            robot_config=robot_cfg,
            position_config=pos_cfg,
            velocity_config=vel_cfg,
            control_spec=ctrl_spec,
            task_mode=str(data.get("task_mode", "pose")),
            task_modes=data.get("task_modes", {}),
            metadata=data.get("metadata", {}),
        )

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict(base_dir=target.parent)
        target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return target

    @classmethod
    def from_json(cls, path: str | Path) -> RobotProfile:
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        return cls.from_dict(data, base_dir=source.parent)

    load_json = from_json


def _shared_and_unique_joints(
    kin: RobotKinematics,
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Partition active joints into joints shared across >=2 EEs vs per-EE unique joints."""
    counts: dict[str, int] = {}
    for ee_name in kin.ee_joint_names:
        for jn in kin.ee_joint_names[ee_name]:
            counts[jn] = counts.get(jn, 0) + 1
    shared = tuple(jn for jn in kin.active_joint_names if counts.get(jn, 0) > 1)
    shared_set = set(shared)
    unique = {
        ee_name: tuple(jn for jn in kin.ee_joint_names[ee_name] if jn not in shared_set)
        for ee_name in kin.ee_joint_names
    }
    return shared, unique


def _build_default_joint_groups(
    kin: RobotKinematics,
    morphology: str,
) -> dict[str, tuple[str, ...]]:
    shared, unique = _shared_and_unique_joints(kin)
    if len(kin.ee_joint_names) >= 2:
        groups: dict[str, tuple[str, ...]] = {}
        if shared:
            groups["torso"] = shared
        for ee_name, jnames in unique.items():
            if jnames:
                groups[ee_name] = jnames
        return groups
    if morphology == "mobile_manipulator":
        prismatic = tuple(
            jn for jn in kin.active_joint_names if not kin.revolute_mask[kin.joint_q_indices[jn]]
        )
        revolute = tuple(
            jn for jn in kin.active_joint_names if kin.revolute_mask[kin.joint_q_indices[jn]]
        )
        groups = {}
        if prismatic:
            groups["base"] = prismatic
        if revolute:
            groups["arm"] = revolute
        return groups
    return {}


def _classify_morphology(kin: RobotKinematics) -> str:
    n_ees = len(kin.ee_joint_names)
    shared, _ = _shared_and_unique_joints(kin)
    if n_ees >= 2:
        return "dual_arm_waist_coupled" if shared else "dual_arm_independent"

    ee_name = next(iter(kin.ee_joint_names))
    dof = len(kin.ee_joint_names[ee_name])
    has_prismatic = bool(np.any(~kin.revolute_mask))
    has_revolute = bool(np.any(kin.revolute_mask))
    if has_prismatic and has_revolute and dof >= 6:
        return "mobile_manipulator"
    if dof == 4 and has_prismatic:
        return "scara_4dof"
    if dof <= 4:
        return f"arm_{dof}dof"
    if dof == 5:
        return "arm_5dof"
    if dof == 6:
        return "cobot_6dof"
    return "redundant_7dof"


def _recommended_task_mode(robot_config: RobotConfig) -> tuple[str, dict[str, str]]:
    per_ee = {ee.name: getattr(ee, "task_mode", "pose") for ee in robot_config.end_effectors}
    unique_modes = set(per_ee.values())
    overall = next(iter(unique_modes)) if len(unique_modes) == 1 else "pose"
    return overall, per_ee


def _with_default_groups(spec: RobotControlSpec | None, default_groups: Mapping[str, tuple[str, ...]], default_mode: ControlMode | str, control_dt: float, *, is_mobile: bool = False) -> RobotControlSpec:
    if spec is not None:
        return spec
    return RobotControlSpec(
        default_mode=ControlMode.coerce(default_mode),
        control_dt=control_dt,
        joint_groups=dict(default_groups),
        default_max_velocity_rad_s=2.0,
        default_max_linear_velocity_m_s=0.6 if is_mobile else 0.5,
        default_max_acceleration_rad_s2=10.0,
        default_max_linear_acceleration_m_s2=2.0,
    )


def infer_profile_from_urdf(
    urdf_path: str | Path,
    *,
    name: str | None = None,
    base_frame: str | None = None,
    ee_frames: str | Sequence[str] | Mapping[str, str] | None = None,
    ee_names: Sequence[str] | None = None,
    tool_offsets: Mapping[str, Pose | Any] | None = None,
    task_mode: str | Mapping[str, str] | None = None,
    task_weights: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
    locked_joint_positions: Mapping[str, float] | None = None,
    nominal_positions: Mapping[str, float] | None = None,
    default_mode: ControlMode | str = ControlMode.POSITION,
    control_dt: float = 0.02,
    control_spec: RobotControlSpec | None = None,
    min_chain_dofs: int = 1,
) -> RobotProfile:
    """Auto-discover robot kinematics from URDF and synthesize a tuned RobotProfile."""
    path = Path(urdf_path)
    auto_mode = task_mode is None and task_weights is None
    robot_cfg = RobotConfig.from_urdf(
        path,
        base_frame=base_frame,
        ee_frames=ee_frames,
        ee_names=ee_names,
        tool_offsets=tool_offsets,
        task_mode=task_mode,
        task_weights=task_weights,
        locked_joint_positions=locked_joint_positions,
        nominal_positions=nominal_positions,
        min_chain_dofs=min_chain_dofs,
        auto_task_mode=auto_mode,
    )
    kin = RobotKinematics(robot_cfg, strict_urdf_check=False)
    morphology = _classify_morphology(kin)
    overall_mode, per_ee_modes = _recommended_task_mode(robot_cfg)

    chain_dofs = [len(jnames) for jnames in kin.ee_joint_names.values()]
    is_redundant = max(chain_dofs, default=0) >= 7
    is_mobile = morphology == "mobile_manipulator"

    pos_cfg = PositionIKConfig(
        posture_weight=1e-3 if is_redundant else 1e-4,
        smooth_weight=1e-3,
        max_restarts=4 if is_redundant else 6,
        prismatic_scale_m=0.25,
    )
    vel_cfg = VelocityIKConfig(
        joint_velocity_scale=0.5,
        horizon_s=max(0.05, control_dt * 5.0),
        posture_gain=0.5 if is_redundant else 0.0,
        limit_mode="qp",
        prismatic_scale_m=0.25,
    )
    groups = _build_default_joint_groups(kin, morphology)
    spec = _with_default_groups(control_spec, groups, default_mode, control_dt, is_mobile=is_mobile)

    return RobotProfile(
        name=name or path.stem,
        morphology=morphology,
        robot_config=robot_cfg,
        position_config=pos_cfg,
        velocity_config=vel_cfg,
        control_spec=spec,
        task_mode=overall_mode,
        task_modes=per_ee_modes,
        metadata={
            "nq": kin.nq,
            "end_effectors": list(kin.ee_frame_ids.keys()),
            "ee_groups": [list(g) for g in kin.ee_groups],
            "has_prismatic": bool(np.any(~kin.revolute_mask)),
            "has_continuous": bool(np.any(kin.continuous_mask)),
        },
    )


def make_6dof_cobot_profile(
    urdf_path: str | Path,
    *,
    name: str | None = None,
    base_frame: str | None = None,
    ee_frame: str | None = None,
    ee_name: str = "ee",
    tool_offset: Pose | Any | None = None,
    task_mode: str = "pose",
    task_weights: Sequence[float] | None = None,
    wrap_full_turn_joints: bool = True,
    default_mode: ControlMode | str = ControlMode.POSITION,
    control_dt: float = 0.02,
    control_spec: RobotControlSpec | None = None,
    locked_joint_positions: Mapping[str, float] | None = None,
    nominal_positions: Mapping[str, float] | None = None,
) -> RobotProfile:
    """Preset profile for 6-DoF industrial/collaborative arms (UR5/UR10, xArm6, etc.)."""
    path = Path(urdf_path)
    ee_frames = {ee_name: ee_frame} if ee_frame is not None else None
    ee_names = None if ee_frame is not None else (ee_name,)
    tool_offsets = {ee_name: tool_offset} if tool_offset is not None else None

    robot_cfg = RobotConfig.from_urdf(
        path,
        base_frame=base_frame,
        ee_frames=ee_frames,
        ee_names=ee_names,
        tool_offsets=tool_offsets,
        task_mode=task_mode,
        task_weights=task_weights,
        locked_joint_positions=locked_joint_positions,
        nominal_positions=nominal_positions,
        auto_task_mode=False,
    )
    pos_cfg = PositionIKConfig(
        posture_weight=1e-4,
        smooth_weight=1e-3,
        max_restarts=6,
        wrap_full_turn_joints=wrap_full_turn_joints,
    )
    vel_cfg = VelocityIKConfig(
        joint_velocity_scale=0.5,
        horizon_s=max(0.05, control_dt * 5.0),
        posture_gain=0.0,
        limit_mode="qp",
    )
    spec = control_spec or RobotControlSpec(
        default_mode=ControlMode.coerce(default_mode),
        control_dt=control_dt,
    )
    return RobotProfile(
        name=name or f"{path.stem}_cobot6",
        morphology="cobot_6dof",
        robot_config=robot_cfg,
        position_config=pos_cfg,
        velocity_config=vel_cfg,
        control_spec=spec,
        task_mode=task_mode,
        metadata={"preset": "6dof_cobot"},
    )


def make_7dof_redundant_profile(
    urdf_path: str | Path,
    *,
    name: str | None = None,
    base_frame: str | None = None,
    ee_frame: str | None = None,
    ee_name: str = "ee",
    tool_offset: Pose | Any | None = None,
    task_mode: str = "pose",
    task_weights: Sequence[float] | None = None,
    posture_weight: float = 1e-3,
    posture_gain: float = 0.5,
    manipulability_gain: float = 0.05,
    default_mode: ControlMode | str = ControlMode.POSITION,
    control_dt: float = 0.02,
    control_spec: RobotControlSpec | None = None,
    locked_joint_positions: Mapping[str, float] | None = None,
    nominal_positions: Mapping[str, float] | None = None,
) -> RobotProfile:
    """Preset profile for 7-DoF redundant arms (Franka Panda, KUKA iiwa, etc.)."""
    path = Path(urdf_path)
    ee_frames = {ee_name: ee_frame} if ee_frame is not None else None
    ee_names = None if ee_frame is not None else (ee_name,)
    tool_offsets = {ee_name: tool_offset} if tool_offset is not None else None

    robot_cfg = RobotConfig.from_urdf(
        path,
        base_frame=base_frame,
        ee_frames=ee_frames,
        ee_names=ee_names,
        tool_offsets=tool_offsets,
        task_mode=task_mode,
        task_weights=task_weights,
        locked_joint_positions=locked_joint_positions,
        nominal_positions=nominal_positions,
        auto_task_mode=False,
    )
    pos_cfg = PositionIKConfig(
        posture_weight=posture_weight,
        smooth_weight=1e-3,
        max_restarts=4,
    )
    vel_cfg = VelocityIKConfig(
        joint_velocity_scale=0.5,
        horizon_s=max(0.05, control_dt * 5.0),
        posture_gain=posture_gain,
        manipulability_gain=manipulability_gain,
        limit_mode="qp",
    )
    spec = control_spec or RobotControlSpec(
        default_mode=ControlMode.coerce(default_mode),
        control_dt=control_dt,
    )
    return RobotProfile(
        name=name or f"{path.stem}_redundant7",
        morphology="redundant_7dof",
        robot_config=robot_cfg,
        position_config=pos_cfg,
        velocity_config=vel_cfg,
        control_spec=spec,
        task_mode=task_mode,
        metadata={"preset": "7dof_redundant"},
    )


def make_dual_arm_profile(
    urdf_path: str | Path,
    *,
    name: str | None = None,
    base_frame: str | None = None,
    ee_frames: Sequence[str] | Mapping[str, str] | None = None,
    left_ee_frame: str | None = None,
    right_ee_frame: str | None = None,
    left_name: str = "left",
    right_name: str = "right",
    tool_offsets: Mapping[str, Pose | Any] | None = None,
    task_mode: str | Mapping[str, str] = "pose",
    task_weights: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
    default_mode: ControlMode | str = ControlMode.POSITION,
    control_dt: float = 0.02,
    control_spec: RobotControlSpec | None = None,
    locked_joint_positions: Mapping[str, float] | None = None,
    nominal_positions: Mapping[str, float] | None = None,
) -> RobotProfile:
    """Preset profile for dual-arm humanoids (independent or waist-coupled)."""
    path = Path(urdf_path)
    resolved_frames = ee_frames
    resolved_names: Sequence[str] | None = None
    if left_ee_frame is not None or right_ee_frame is not None:
        if left_ee_frame is None or right_ee_frame is None:
            raise ValueError("Provide both left_ee_frame and right_ee_frame, or use ee_frames")
        resolved_frames = {left_name: left_ee_frame, right_name: right_ee_frame}
    elif resolved_frames is None:
        resolved_names = (left_name, right_name)

    robot_cfg = RobotConfig.from_urdf(
        path,
        base_frame=base_frame,
        ee_frames=resolved_frames,
        ee_names=resolved_names,
        tool_offsets=tool_offsets,
        task_mode=task_mode,
        task_weights=task_weights,
        locked_joint_positions=locked_joint_positions,
        nominal_positions=nominal_positions,
        auto_task_mode=False,
    )
    if len(robot_cfg.end_effectors) < 2:
        raise ValueError(
            f"make_dual_arm_profile expected at least 2 end-effectors, got {len(robot_cfg.end_effectors)}"
        )

    kin = RobotKinematics(robot_cfg, strict_urdf_check=False)
    shared, unique = _shared_and_unique_joints(kin)
    is_coupled = bool(shared)
    morphology = "dual_arm_waist_coupled" if is_coupled else "dual_arm_independent"
    overall_mode, per_ee_modes = _recommended_task_mode(robot_cfg)

    pos_cfg = PositionIKConfig(
        posture_weight=1e-3,
        smooth_weight=1e-3,
        max_restarts=4,
    )
    vel_cfg = VelocityIKConfig(
        joint_velocity_scale=0.5,
        horizon_s=max(0.05, control_dt * 5.0),
        posture_gain=0.4,
        limit_mode="qp",
    )
    groups = _build_default_joint_groups(kin, morphology)
    spec = _with_default_groups(control_spec, groups, default_mode, control_dt)

    return RobotProfile(
        name=name or f"{path.stem}_dual_arm",
        morphology=morphology,
        robot_config=robot_cfg,
        position_config=pos_cfg,
        velocity_config=vel_cfg,
        control_spec=spec,
        task_mode=overall_mode,
        task_modes=per_ee_modes,
        metadata={
            "preset": "dual_arm",
            "waist_coupled": is_coupled,
            "shared_joints": list(shared),
            "arm_joints": {k: list(v) for k, v in unique.items()},
        },
    )


def make_mobile_manipulator_profile(
    urdf_path: str | Path,
    *,
    name: str | None = None,
    base_frame: str | None = None,
    ee_frame: str | None = None,
    ee_name: str = "ee",
    tool_offset: Pose | Any | None = None,
    task_mode: str = "pose",
    task_weights: Sequence[float] | None = None,
    prismatic_scale_m: float = 0.25,
    default_mode: ControlMode | str = ControlMode.POSITION,
    control_dt: float = 0.02,
    control_spec: RobotControlSpec | None = None,
    locked_joint_positions: Mapping[str, float] | None = None,
    nominal_positions: Mapping[str, float] | None = None,
) -> RobotProfile:
    """Preset profile for prismatic-rail / lift / mobile-base manipulators."""
    path = Path(urdf_path)
    ee_frames = {ee_name: ee_frame} if ee_frame is not None else None
    ee_names = None if ee_frame is not None else (ee_name,)
    tool_offsets = {ee_name: tool_offset} if tool_offset is not None else None

    robot_cfg = RobotConfig.from_urdf(
        path,
        base_frame=base_frame,
        ee_frames=ee_frames,
        ee_names=ee_names,
        tool_offsets=tool_offsets,
        task_mode=task_mode,
        task_weights=task_weights,
        locked_joint_positions=locked_joint_positions,
        nominal_positions=nominal_positions,
        auto_task_mode=False,
    )
    kin = RobotKinematics(robot_cfg, strict_urdf_check=False)
    pos_cfg = PositionIKConfig(
        posture_weight=1e-3,
        smooth_weight=1e-3,
        max_restarts=4,
        prismatic_scale_m=prismatic_scale_m,
    )
    vel_cfg = VelocityIKConfig(
        joint_velocity_scale=0.5,
        horizon_s=max(0.05, control_dt * 5.0),
        posture_gain=0.3,
        limit_mode="qp",
        prismatic_scale_m=prismatic_scale_m,
    )
    groups = _build_default_joint_groups(kin, "mobile_manipulator")
    spec = _with_default_groups(control_spec, groups, default_mode, control_dt, is_mobile=True)

    return RobotProfile(
        name=name or f"{path.stem}_mobile",
        morphology="mobile_manipulator",
        robot_config=robot_cfg,
        position_config=pos_cfg,
        velocity_config=vel_cfg,
        control_spec=spec,
        task_mode=task_mode,
        metadata={
            "preset": "mobile_manipulator",
            "prismatic_joints": list(groups.get("base", ())),
            "revolute_joints": list(groups.get("arm", ())),
        },
    )
