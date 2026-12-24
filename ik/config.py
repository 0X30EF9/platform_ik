"""Configuration dataclasses and robot presets for general-purpose IK."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any

from .types import Pose


DEFAULT_URDF_PATH = Path(__file__).with_name("urdf") / "biped_s45.urdf"


@dataclass(frozen=True)
class EndEffectorConfig:
    """Specification of a single end-effector target frame and optional active joint whitelist."""

    name: str
    frame_name: str
    parent_joint: str | None = None
    tool_offset: Pose | None = None
    active_joints: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.frame_name:
            raise ValueError("EndEffectorConfig requires non-empty name and frame_name")
        if self.active_joints is not None:
            object.__setattr__(self, "active_joints", tuple(self.active_joints))


@dataclass(frozen=True)
class RobotConfig:
    """Robot kinematic specification driven by URDF and end-effector whitelists."""

    urdf_path: Path
    end_effectors: tuple[EndEffectorConfig, ...]
    base_frame: str = "base_link"
    locked_joint_positions: Mapping[str, float] = field(default_factory=dict)
    nominal_positions: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "urdf_path", Path(self.urdf_path))
        ees = tuple(self.end_effectors)
        if not ees:
            raise ValueError("RobotConfig requires at least one EndEffectorConfig")
        names = [ee.name for ee in ees]
        if len(set(names)) != len(names):
            raise ValueError("EndEffectorConfig names must be unique")
        object.__setattr__(self, "end_effectors", ees)
        object.__setattr__(self, "locked_joint_positions", dict(self.locked_joint_positions))
        object.__setattr__(self, "nominal_positions", dict(self.nominal_positions))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, base_dir: Path | None = None) -> RobotConfig:
        """Construct a RobotConfig from a plain dict (e.g. loaded from JSON/YAML)."""
        raw_urdf = Path(data["urdf_path"])
        if base_dir is not None and not raw_urdf.is_absolute():
            raw_urdf = (base_dir / raw_urdf).resolve()

        ees: list[EndEffectorConfig] = []
        for item in data["end_effectors"]:
            offset = None
            if item.get("tool_offset") is not None:
                offset = Pose.from_any(item["tool_offset"])
            active = item.get("active_joints")
            ees.append(
                EndEffectorConfig(
                    name=item["name"],
                    frame_name=item["frame_name"],
                    parent_joint=item.get("parent_joint"),
                    tool_offset=offset,
                    active_joints=tuple(active) if active is not None else None,
                )
            )
        return cls(
            urdf_path=raw_urdf,
            end_effectors=tuple(ees),
            base_frame=data.get("base_frame", "base_link"),
            locked_joint_positions=data.get("locked_joint_positions", {}),
            nominal_positions=data.get("nominal_positions", {}),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> RobotConfig:
        config_path = Path(path)
        data = json.loads(config_path.read_text(encoding="utf-8"))
        return cls.from_dict(data, base_dir=config_path.parent)


@dataclass(frozen=True)
class PositionIKConfig:
    """Hyperparameters for general position IK.

    LM scales damping by the task Jacobian unless ``damping_mode="fixed"``.
    ``max_step_rad`` bounds the entire solve relative to the initial posture.
    With ``trust_region_step="auto"``, the adaptive infinity-norm radius starts
    at its floor of 0.5, or 0.12 when ``max_step_rad`` is set. Good agreement
    between actual and predicted cost reduction lets the radius expand. Poor
    agreement or rejection shrinks it toward that floor. LM damping handles
    further step-size backtracking.
    A positive float fixes the per-trial limit. None disables it.

    URDF ``continuous`` joints always wrap on S¹. With LM, ``wrap_full_turn_joints=True``
    also treats scalar revolute joints spanning at least 2*pi - 1e-6 radians as
    seamless. Leave this off for physical stops or cable limits. Capped solves
    return unwrapped angles relative to the start, possibly beyond the seam.
    """

    backend: str = "lm"
    pos_weight: float = 100.0
    ori_weight: float = 10.0
    posture_weight: float = 1e-4
    smooth_weight: float = 1e-3
    pos_tolerance: float = 1e-4
    ori_tolerance: float = 1e-4
    max_iterations: int = 120
    max_restarts: int = 4
    max_step_rad: float | None = None
    damping_min: float = 1e-6
    damping_init: float = 1e-3
    damping_max: float = 1e2
    desired_limit_margin_rad: float = 0.10
    limit_repulsion_zone_rad: float = 0.35
    limit_repulsion_weight: float = 0.08
    use_so: bool = False
    cache_dir: Path | None = None
    jit: bool = False
    damping_mode: str = "marquardt"
    trust_region_step: float | str | None = "auto"
    proximal_fallback: bool = True
    wrap_full_turn_joints: bool = False

    def __post_init__(self) -> None:
        if self.backend not in ("lm", "casadi"):
            raise ValueError("backend must be 'lm' or 'casadi'")
        if not isinstance(self.damping_mode, str) or self.damping_mode not in ("fixed", "relative", "marquardt"):
            raise ValueError("damping_mode must be 'fixed', 'relative' or 'marquardt'")
        step = self.trust_region_step
        if step is not None and not (
            (isinstance(step, str) and step == "auto")
            or (isinstance(step, Real) and not isinstance(step, bool) and math.isfinite(step) and step > 0.0)
        ):
            raise ValueError("trust_region_step must be 'auto', None or a positive finite number")
        if not isinstance(self.proximal_fallback, bool):
            raise ValueError("proximal_fallback must be a boolean")
        if not isinstance(self.wrap_full_turn_joints, bool):
            raise ValueError("wrap_full_turn_joints must be a boolean")
        if self.wrap_full_turn_joints and self.backend == "casadi":
            raise ValueError("wrap_full_turn_joints requires the 'lm' backend")
        if self.pos_weight < 0.0 or self.ori_weight < 0.0:
            raise ValueError("task weights must be non-negative")
        if self.pos_weight == 0.0 and self.ori_weight == 0.0:
            raise ValueError("at least one of pos_weight or ori_weight must be positive")
        if self.posture_weight < 0.0 or self.smooth_weight < 0.0:
            raise ValueError("regularization weights must be non-negative")
        if self.pos_tolerance <= 0.0 or self.ori_tolerance <= 0.0:
            raise ValueError("tolerances must be positive")
        if self.max_iterations <= 0 or self.max_restarts < 0:
            raise ValueError("max_iterations must be positive and max_restarts non-negative")
        if self.max_step_rad is not None and (
            not math.isfinite(self.max_step_rad) or self.max_step_rad <= 0.0
        ):
            raise ValueError("max_step_rad must be positive and finite")
        if (
            not math.isfinite(self.desired_limit_margin_rad)
            or self.desired_limit_margin_rad < 0.0
            or not math.isfinite(self.limit_repulsion_zone_rad)
            or self.limit_repulsion_zone_rad < 0.0
            or not math.isfinite(self.limit_repulsion_weight)
            or self.limit_repulsion_weight < 0.0
        ):
            raise ValueError("limit margin/repulsion parameters must be finite and non-negative")
        if self.cache_dir is not None:
            object.__setattr__(self, "cache_dir", Path(self.cache_dir))


@dataclass(frozen=True)
class VelocityIKConfig:
    """Hyperparameters for general differential / velocity IK."""

    joint_velocity_scale: float = 0.05
    horizon_s: float = 0.1
    angular_weight_m: float = 0.25
    max_relative_twist_error: float = 0.02
    min_damping: float = 1e-4
    max_damping: float = 5e-2
    singularity_threshold: float = 0.02
    limit_mode: str = "qp"
    limit_tolerance: float = 1e-3
    posture_gain: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.joint_velocity_scale <= 1.0:
            raise ValueError("joint_velocity_scale must be in (0, 1]")
        if not math.isfinite(self.horizon_s) or self.horizon_s <= 0.0:
            raise ValueError("horizon_s must be positive and finite")
        if not math.isfinite(self.angular_weight_m) or self.angular_weight_m <= 0.0:
            raise ValueError("angular_weight_m must be positive and finite")
        if not math.isfinite(self.max_relative_twist_error) or self.max_relative_twist_error <= 0.0:
            raise ValueError("max_relative_twist_error must be positive and finite")
        if self.min_damping <= 0.0 or self.max_damping < self.min_damping:
            raise ValueError("damping bounds must satisfy 0 < min_damping <= max_damping")
        if self.singularity_threshold < 0.0:
            raise ValueError("singularity_threshold must be non-negative")
        if self.limit_mode not in ("qp", "scale"):
            raise ValueError("limit_mode must be 'qp' or 'scale'")
        if not math.isfinite(self.limit_tolerance) or self.limit_tolerance < 0.0:
            raise ValueError("limit_tolerance must be finite and non-negative")
        if not math.isfinite(self.posture_gain) or self.posture_gain < 0.0:
            raise ValueError("posture_gain must be finite and non-negative")


@dataclass(frozen=True)
class LineTrackingConfig:
    """Gains and saturation limits for closed-loop straight-line tracking."""

    lateral_gain: float = 4.0
    max_lateral_ratio: float = 0.25
    max_lateral_speed_m_s: float = 0.05
    orientation_gain: float = 4.0
    max_angular_speed_rad_s: float = 0.5
    hold_when_stopped: bool = True

    def __post_init__(self) -> None:
        if self.lateral_gain < 0.0 or self.orientation_gain < 0.0:
            raise ValueError("tracking gains must be non-negative")
        if self.max_lateral_ratio <= 0.0 or self.max_lateral_speed_m_s < 0.0:
            raise ValueError("lateral saturation limits must be valid")
        if self.max_angular_speed_rad_s < 0.0:
            raise ValueError("max_angular_speed_rad_s must be non-negative")


LEJU_LEFT_ARM_JOINTS: tuple[str, ...] = tuple(f"zarm_l{i}_joint" for i in range(1, 8))
LEJU_RIGHT_ARM_JOINTS: tuple[str, ...] = tuple(f"zarm_r{i}_joint" for i in range(1, 8))

LEJU_COMFORTABLE_NOMINAL: dict[str, float] = {
    "zarm_l1_joint": -0.25,
    "zarm_l2_joint": 0.15,
    "zarm_l3_joint": 0.10,
    "zarm_l4_joint": -1.00,
    "zarm_l5_joint": 0.0,
    "zarm_l6_joint": 0.0,
    "zarm_l7_joint": 0.0,
    "zarm_r1_joint": -0.25,
    "zarm_r2_joint": -0.15,
    "zarm_r3_joint": -0.10,
    "zarm_r4_joint": -1.00,
    "zarm_r5_joint": 0.0,
    "zarm_r6_joint": 0.0,
    "zarm_r7_joint": 0.0,
}


def leju_dual_arm_config(
    urdf_path: str | Path | None = None,
    *,
    use_urdf_tcp: bool = True,
    left_tool_offset: Pose | None = None,
    right_tool_offset: Pose | None = None,
    nominal_positions: Mapping[str, float] | None = None,
) -> RobotConfig:
    """Create a RobotConfig for Leju dual-arm biped URDFs (s40-s49, incl. dexterous-hand variants)."""
    resolved = DEFAULT_URDF_PATH if urdf_path is None else Path(urdf_path)
    if not resolved.is_absolute() and not resolved.exists():
        candidate = Path(__file__).resolve().parent / resolved
        if candidate.exists():
            resolved = candidate

    if use_urdf_tcp:
        left_ee = EndEffectorConfig(
            name="left",
            frame_name="zarm_l7_end_effector",
            tool_offset=left_tool_offset,
            active_joints=LEJU_LEFT_ARM_JOINTS,
        )
        right_ee = EndEffectorConfig(
            name="right",
            frame_name="zarm_r7_end_effector",
            tool_offset=right_tool_offset,
            active_joints=LEJU_RIGHT_ARM_JOINTS,
        )
    else:
        left_ee = EndEffectorConfig(
            name="left",
            frame_name="L_ee",
            parent_joint="zarm_l7_joint",
            tool_offset=left_tool_offset or Pose.identity(),
            active_joints=LEJU_LEFT_ARM_JOINTS,
        )
        right_ee = EndEffectorConfig(
            name="right",
            frame_name="R_ee",
            parent_joint="zarm_r7_joint",
            tool_offset=right_tool_offset or Pose.identity(),
            active_joints=LEJU_RIGHT_ARM_JOINTS,
        )

    return RobotConfig(
        urdf_path=resolved,
        end_effectors=(left_ee, right_ee),
        base_frame="base_link",
        nominal_positions=LEJU_COMFORTABLE_NOMINAL if nominal_positions is None else nominal_positions,
    )
