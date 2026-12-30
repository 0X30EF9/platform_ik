"""Configuration dataclasses for general-purpose IK."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from .types import Pose, validate_task_weights


TASK_MODES: tuple[str, ...] = (
    "pose",
    "position_only",
    "axis_free",
    "orientation_only",
    "position_yaw",
)

_TASK_MODE_WEIGHTS: dict[str, tuple[float, float, float, float, float, float]] = {
    "pose": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    "position_only": (1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
    "axis_free": (1.0, 1.0, 1.0, 1.0, 1.0, 0.0),
    "orientation_only": (0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
    "position_yaw": (1.0, 1.0, 1.0, 0.0, 0.0, 1.0),
}

_MOVABLE_URDF_JOINT_TYPES = frozenset({"revolute", "continuous", "prismatic"})


def validate_task_mode(mode: str, name: str = "task_mode") -> str:
    if not isinstance(mode, str) or mode not in TASK_MODES:
        raise ValueError(f"{name} must be one of {TASK_MODES}, got {mode!r}")
    return mode


def resolve_task_weights(
    task_mode: str,
    task_weights: Sequence[float] | None,
) -> tuple[str, tuple[float, float, float, float, float, float]]:
    """Return canonical (mode_kind, 6-tuple weights) for an end-effector task."""
    mode = validate_task_mode(task_mode)
    if task_weights is None:
        if mode == "axis_free":
            return "axis_free", _TASK_MODE_WEIGHTS[mode]
        if mode == "position_yaw":
            return "position_yaw", _TASK_MODE_WEIGHTS[mode]
        return "cartesian", _TASK_MODE_WEIGHTS[mode]
    weights = validate_task_weights(task_weights)
    if mode == "axis_free":
        w5 = (*weights[:5], 0.0)
        if not any(x > 0.0 for x in w5[:5]):
            raise ValueError("axis_free task_weights must have at least one positive component in indices 0..4")
        return "axis_free", w5
    if mode == "position_yaw" and weights[3] == 0.0 and weights[4] == 0.0 and weights[5] > 0.0:
        return "position_yaw", weights
    return "cartesian", weights


def _infer_chain_task_mode(chain: Sequence[tuple[str, str, np.ndarray]]) -> str:
    """Infer a sensible default task mode from a chain's movable joints."""
    n_dof = len(chain)
    if n_dof <= 3:
        return "position_only"
    if n_dof == 4:
        rev_axes = [ax for _, jtype, ax in chain if jtype in ("revolute", "continuous")]
        n_pris = sum(1 for _, jtype, _ in chain if jtype == "prismatic")
        if rev_axes and (n_pris >= 1 or len(rev_axes) == 4):
            ref = rev_axes[0]
            if all(abs(float(np.dot(ax, ref))) > 0.999 for ax in rev_axes[1:]):
                return "position_yaw"
        return "position_only"
    if n_dof == 5:
        return "axis_free"
    return "pose"


@dataclass(frozen=True)
class EndEffectorConfig:
    """Specification of a single end-effector target frame and optional active joint whitelist."""

    name: str
    frame_name: str
    parent_joint: str | None = None
    tool_offset: Pose | None = None
    active_joints: tuple[str, ...] | None = None
    task_mode: str = "pose"
    task_weights: tuple[float, float, float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.frame_name:
            raise ValueError("EndEffectorConfig requires non-empty name and frame_name")
        if self.active_joints is not None:
            object.__setattr__(self, "active_joints", tuple(self.active_joints))
        validate_task_mode(self.task_mode)
        if self.task_weights is not None:
            _, w = resolve_task_weights(self.task_mode, self.task_weights)
            object.__setattr__(self, "task_weights", w)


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
            raw_weights = item.get("task_weights")
            ees.append(
                EndEffectorConfig(
                    name=item["name"],
                    frame_name=item["frame_name"],
                    parent_joint=item.get("parent_joint"),
                    tool_offset=offset,
                    active_joints=tuple(active) if active is not None else None,
                    task_mode=item.get("task_mode", "pose"),
                    task_weights=validate_task_weights(raw_weights) if raw_weights is not None else None,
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

    @classmethod
    def from_urdf(
        cls,
        urdf_path: str | Path,
        *,
        base_frame: str | None = None,
        ee_frames: str | Sequence[str] | Mapping[str, str] | None = None,
        ee_names: Sequence[str] | None = None,
        tool_offsets: Mapping[str, Any] | None = None,
        task_mode: str | Mapping[str, str] | None = None,
        task_weights: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
        locked_joint_positions: Mapping[str, float] | None = None,
        nominal_positions: Mapping[str, float] | None = None,
        min_chain_dofs: int = 1,
        auto_task_mode: bool = False,
    ) -> RobotConfig:
        """Auto-discover base frame, end-effector frames, and active chains from a URDF."""
        path = Path(urdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"URDF file not found: {path}")
        if not isinstance(min_chain_dofs, int) or isinstance(min_chain_dofs, bool) or min_chain_dofs < 0:
            raise ValueError("min_chain_dofs must be a non-negative integer")

        root = ET.fromstring(path.read_bytes())
        links: list[str] = []
        link_set: set[str] = set()
        for link_el in root.findall("link"):
            lname = link_el.get("name")
            if lname and lname not in link_set:
                links.append(lname)
                link_set.add(lname)
        if not links:
            raise ValueError(f"URDF '{path}' contains no <link> elements")

        children_of: dict[str, list[tuple[str, str, str, np.ndarray]]] = {n: [] for n in links}
        parent_of: dict[str, tuple[str, str, str, np.ndarray]] = {}
        joint_names: set[str] = set()
        joint_child_link: dict[str, str] = {}
        for joint_el in root.findall("joint"):
            jname = joint_el.get("name", "")
            jtype = joint_el.get("type", "fixed")
            p_el = joint_el.find("parent")
            c_el = joint_el.find("child")
            if p_el is None or c_el is None:
                continue
            plink = p_el.get("link")
            clink = c_el.get("link")
            if not plink or not clink:
                continue
            joint_names.add(jname)
            joint_child_link[jname] = clink
            axis_el = joint_el.find("axis")
            axis = np.array([1.0, 0.0, 0.0], dtype=float)
            if axis_el is not None and axis_el.get("xyz"):
                raw_ax = np.fromstring(axis_el.get("xyz", "1 0 0"), sep=" ", dtype=float)
                if raw_ax.shape == (3,) and np.isfinite(raw_ax).all():
                    norm = float(np.linalg.norm(raw_ax))
                    if norm > 1e-12:
                        axis = raw_ax / norm
            children_of.setdefault(plink, []).append((jname, jtype, clink, axis))
            parent_of[clink] = (plink, jname, jtype, axis)

        def _reachable_descendants(start: str) -> list[str]:
            order: list[str] = []
            stack = [start]
            seen = {start}
            while stack:
                curr = stack.pop()
                order.append(curr)
                for _, _, ch, _ in reversed(children_of.get(curr, ())):
                    if ch not in seen:
                        seen.add(ch)
                        stack.append(ch)
            return order

        roots = [n for n in links if n not in parent_of]
        if base_frame is None:
            if len(roots) == 1:
                cand = roots[0]
                if (
                    cand == "world"
                    and len(children_of.get(cand, ())) == 1
                    and children_of[cand][0][1] == "fixed"
                ):
                    resolved_base = children_of[cand][0][2]
                else:
                    resolved_base = cand
            elif roots:
                preferred = ("base_link", "base", "pelvis", "torso_link", "torso")
                resolved_base = next((p for p in preferred if p in roots), None) or max(
                    roots, key=lambda r: len(_reachable_descendants(r))
                )
            else:
                resolved_base = links[0]
        else:
            resolved_base = str(base_frame)
            if resolved_base != "universe" and resolved_base not in link_set and resolved_base not in joint_names:
                raise ValueError(f"base_frame '{resolved_base}' not found in URDF '{path}'")

        def _chain_to_base(frame_name: str) -> list[tuple[str, str, np.ndarray]] | None:
            chain: list[tuple[str, str, np.ndarray]] = []
            curr = frame_name if frame_name in link_set else joint_child_link.get(frame_name, frame_name)
            target_base = (
                resolved_base
                if resolved_base in link_set or resolved_base == "universe"
                else joint_child_link.get(resolved_base, resolved_base)
            )
            visited: set[str] = set()
            while curr != target_base and curr in parent_of and curr not in visited:
                visited.add(curr)
                plink, jname, jtype, axis = parent_of[curr]
                if jtype in _MOVABLE_URDF_JOINT_TYPES:
                    chain.append((jname, jtype, axis))
                curr = plink
            if target_base != "universe" and curr != target_base:
                return None
            chain.reverse()
            return chain

        if ee_frames is None:
            if resolved_base == "universe":
                reachable = links
            else:
                reachable_set = set(_reachable_descendants(resolved_base))
                reachable = [n for n in links if n in reachable_set]
            leaf_chains: list[tuple[str, list[tuple[str, str, np.ndarray]]]] = []
            for lname in reachable:
                if children_of.get(lname):
                    continue
                ch = _chain_to_base(lname)
                if ch is not None and len(ch) >= min_chain_dofs:
                    leaf_chains.append((lname, ch))
            if not leaf_chains:
                raise ValueError(
                    f"No leaf links with >= {min_chain_dofs} movable DoFs found under base '{resolved_base}'"
                )
            if min_chain_dofs <= 1:
                max_dof = max(len(ch) for _, ch in leaf_chains)
                if max_dof >= 3:
                    substantial = [(ln, ch) for ln, ch in leaf_chains if len(ch) >= 3]
                    if substantial:
                        leaf_chains = substantial
            discovered_frames = [ln for ln, _ in leaf_chains]
            if ee_names is not None:
                names_list = list(ee_names)
                if len(names_list) != len(discovered_frames):
                    raise ValueError(
                        f"ee_names length ({len(names_list)}) must match discovered leaf count ({len(discovered_frames)})"
                    )
                ee_pairs = list(zip(names_list, discovered_frames))
            else:
                ee_pairs = [(f, f) for f in discovered_frames]
        elif isinstance(ee_frames, Mapping):
            if not ee_frames:
                raise ValueError("ee_frames mapping must not be empty")
            ee_pairs = [(str(k), str(v)) for k, v in ee_frames.items()]
        elif isinstance(ee_frames, str):
            if ee_names is not None:
                names_list = list(ee_names)
                if len(names_list) != 1:
                    raise ValueError("ee_names must have length 1 when ee_frames is a single string")
                ee_pairs = [(str(names_list[0]), ee_frames)]
            else:
                ee_pairs = [(ee_frames, ee_frames)]
        else:
            frames_list = [str(f) for f in ee_frames]
            if not frames_list:
                raise ValueError("ee_frames must not be empty")
            if ee_names is not None:
                names_list = list(ee_names)
                if len(names_list) != len(frames_list):
                    raise ValueError(
                        f"ee_names length ({len(names_list)}) must match ee_frames length ({len(frames_list)})"
                    )
                ee_pairs = [(str(n), f) for n, f in zip(names_list, frames_list)]
            else:
                ee_pairs = [(f, f) for f in frames_list]

        ees: list[EndEffectorConfig] = []
        for ename, fname in ee_pairs:
            if fname not in link_set and fname not in joint_names:
                raise ValueError(f"End-effector frame '{fname}' not found in URDF '{path}'")

            offset = None
            if tool_offsets is not None:
                raw_off = tool_offsets.get(ename, tool_offsets.get(fname))
                if raw_off is not None:
                    offset = Pose.from_any(raw_off)

            if isinstance(task_mode, str):
                ee_mode = task_mode
            elif isinstance(task_mode, Mapping):
                ee_mode = task_mode.get(ename, task_mode.get(fname))
                if ee_mode is None:
                    if auto_task_mode:
                        ch = _chain_to_base(fname) or []
                        ee_mode = _infer_chain_task_mode(ch)
                    else:
                        ee_mode = "pose"
            elif auto_task_mode:
                ch = _chain_to_base(fname) or []
                ee_mode = _infer_chain_task_mode(ch)
            else:
                ee_mode = "pose"

            ee_weights: tuple[float, float, float, float, float, float] | None = None
            if task_weights is not None:
                if isinstance(task_weights, Mapping):
                    raw_w = task_weights.get(ename, task_weights.get(fname))
                    if raw_w is not None:
                        ee_weights = validate_task_weights(raw_w)
                else:
                    ee_weights = validate_task_weights(task_weights)

            ees.append(
                EndEffectorConfig(
                    name=ename,
                    frame_name=fname,
                    tool_offset=offset,
                    task_mode=ee_mode,
                    task_weights=ee_weights,
                )
            )

        return cls(
            urdf_path=path,
            end_effectors=tuple(ees),
            base_frame=resolved_base,
            locked_joint_positions=locked_joint_positions or {},
            nominal_positions=nominal_positions or {},
        )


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
    task_mode: str | None = None
    task_weights: tuple[float, float, float, float, float, float] | None = None
    max_step_m: float | None = None
    prismatic_scale_m: float = 0.25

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
        if self.task_mode is not None:
            validate_task_mode(self.task_mode)
        if self.task_weights is not None:
            _, w = resolve_task_weights(self.task_mode or "pose", self.task_weights)
            object.__setattr__(self, "task_weights", w)
        if self.max_step_m is not None and (
            isinstance(self.max_step_m, bool)
            or not isinstance(self.max_step_m, Real)
            or not math.isfinite(self.max_step_m)
            or self.max_step_m <= 0.0
        ):
            raise ValueError("max_step_m must be positive and finite")
        if (
            isinstance(self.prismatic_scale_m, bool)
            or not isinstance(self.prismatic_scale_m, Real)
            or not math.isfinite(self.prismatic_scale_m)
            or self.prismatic_scale_m <= 0.0
        ):
            raise ValueError("prismatic_scale_m must be positive and finite")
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
    task_mode: str | None = None
    task_weights: tuple[float, float, float, float, float, float] | None = None
    max_joint_acc: float | Mapping[str, float] | None = None
    dt: float | None = None
    manipulability_gain: float = 0.0
    prismatic_scale_m: float = 0.25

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
        if self.task_mode is not None:
            validate_task_mode(self.task_mode)
        if self.task_weights is not None:
            _, w = resolve_task_weights(self.task_mode or "pose", self.task_weights)
            object.__setattr__(self, "task_weights", w)
        if self.max_joint_acc is not None:
            if isinstance(self.max_joint_acc, Mapping):
                cleaned: dict[str, float] = {}
                for k, v in self.max_joint_acc.items():
                    if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v <= 0.0:
                        raise ValueError(f"max_joint_acc['{k}'] must be positive and finite")
                    cleaned[str(k)] = float(v)
                object.__setattr__(self, "max_joint_acc", cleaned)
            elif (
                isinstance(self.max_joint_acc, bool)
                or not isinstance(self.max_joint_acc, Real)
                or not math.isfinite(self.max_joint_acc)
                or self.max_joint_acc <= 0.0
            ):
                raise ValueError("max_joint_acc must be positive and finite")
        if self.dt is not None and (
            isinstance(self.dt, bool)
            or not isinstance(self.dt, Real)
            or not math.isfinite(self.dt)
            or self.dt <= 0.0
        ):
            raise ValueError("dt must be positive and finite")
        if (
            isinstance(self.manipulability_gain, bool)
            or not isinstance(self.manipulability_gain, Real)
            or not math.isfinite(self.manipulability_gain)
            or self.manipulability_gain < 0.0
        ):
            raise ValueError("manipulability_gain must be finite and non-negative")
        if (
            isinstance(self.prismatic_scale_m, bool)
            or not isinstance(self.prismatic_scale_m, Real)
            or not math.isfinite(self.prismatic_scale_m)
            or self.prismatic_scale_m <= 0.0
        ):
            raise ValueError("prismatic_scale_m must be positive and finite")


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


DEFAULT_URDF_PATH = Path(__file__).with_name("urdf") / "biped_s45.urdf"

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
