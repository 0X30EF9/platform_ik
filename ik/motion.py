"""Collision-free natural posture IK, Bi-RRT path planning, and C2 minimum-jerk trajectories."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Real
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.interpolate import BSpline

from .calibration.profile import CalibrationProfile
from .control import JointMapping, RobotControlSpec, TrajectoryPoint
from .position_ik import GeneralPositionIK
from .types import IKCandidate, IKResult, Pose
from .velocity_ik import GeneralVelocityIK

if TYPE_CHECKING:
    from .collision import CollisionModel, CollisionReport


_TORSO_TOKENS = ("waist", "torso", "chest", "spine", "pelvis", "lumbar", "abdomen")
_BASE_TOKENS = ("base", "rail", "lift", "slide", "gantry", "chassis")
_SHOULDER_TOKENS = ("shoulder", "hip", "j1", "joint1", "j2", "joint2")
_WRIST_TOKENS = ("wrist", "hand", "flange", "tool", "j6", "j7", "joint6", "joint7")


def _check_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite number")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return val


def _check_nonnegative_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a non-negative finite number")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be non-negative and finite")
    return val


def _validate_limit_override(
    value: float | Mapping[str, float] | None,
    name: str,
) -> float | dict[str, float] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return {str(k): _check_positive_finite(v, f"{name}['{k}']") for k, v in value.items()}
    return _check_positive_finite(value, name)


@dataclass(frozen=True)
class NaturalMotionConfig:
    """Configuration for collision-free natural posture IK, RRT planning, and smoothing."""

    collision_margin_m: float = 0.015
    clearance_influence_m: float = 0.08
    joint_effort_weights: Mapping[str, float] | None = None
    posture_weight: float = 0.35
    continuity_weight: float = 1.0
    clearance_weight: float = 0.8
    manipulability_weight: float = 0.15
    limit_margin_weight: float = 0.25
    max_joint_vel: float | Mapping[str, float] | None = None
    max_joint_acc: float | Mapping[str, float] | None = None
    max_joint_jerk: float | Mapping[str, float] | None = None
    default_max_vel_rad_s: float = 2.0
    default_max_vel_m_s: float = 0.5
    default_max_acc_rad_s2: float = 8.0
    default_max_acc_m_s2: float = 2.0
    default_max_jerk_rad_s3: float = 40.0
    default_max_jerk_m_s3: float = 10.0
    rrt_max_iters: int = 400
    rrt_step_rad: float = 0.25
    rrt_goal_bias: float = 0.2
    shortcut_iters: int = 60
    nullspace_polish_iters: int = 10
    nullspace_step_size: float = 0.08
    max_ik_candidates: int = 12
    path_check_step_rad: float = 0.05
    path_check_step_m: float = 0.02
    velocity_repulsion_gain: float = 1.2
    rng_seed: int = 42

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "collision_margin_m",
            _check_nonnegative_finite(self.collision_margin_m, "collision_margin_m"),
        )
        object.__setattr__(
            self,
            "clearance_influence_m",
            _check_positive_finite(self.clearance_influence_m, "clearance_influence_m"),
        )
        if self.joint_effort_weights is not None:
            weights = {
                str(k): _check_positive_finite(v, f"joint_effort_weights['{k}']")
                for k, v in self.joint_effort_weights.items()
            }
            object.__setattr__(self, "joint_effort_weights", weights)
        for field_name in (
            "posture_weight",
            "continuity_weight",
            "clearance_weight",
            "manipulability_weight",
            "limit_margin_weight",
            "velocity_repulsion_gain",
        ):
            object.__setattr__(
                self,
                field_name,
                _check_nonnegative_finite(getattr(self, field_name), field_name),
            )
        object.__setattr__(
            self, "max_joint_vel", _validate_limit_override(self.max_joint_vel, "max_joint_vel")
        )
        object.__setattr__(
            self, "max_joint_acc", _validate_limit_override(self.max_joint_acc, "max_joint_acc")
        )
        object.__setattr__(
            self, "max_joint_jerk", _validate_limit_override(self.max_joint_jerk, "max_joint_jerk")
        )
        for field_name in (
            "default_max_vel_rad_s",
            "default_max_vel_m_s",
            "default_max_acc_rad_s2",
            "default_max_acc_m_s2",
            "default_max_jerk_rad_s3",
            "default_max_jerk_m_s3",
            "rrt_step_rad",
            "nullspace_step_size",
            "path_check_step_rad",
            "path_check_step_m",
        ):
            object.__setattr__(
                self,
                field_name,
                _check_positive_finite(getattr(self, field_name), field_name),
            )
        gb = _check_nonnegative_finite(self.rrt_goal_bias, "rrt_goal_bias")
        if gb > 1.0:
            raise ValueError("rrt_goal_bias must be in [0, 1]")
        object.__setattr__(self, "rrt_goal_bias", gb)
        if isinstance(self.rrt_max_iters, bool) or int(self.rrt_max_iters) < 1:
            raise ValueError("rrt_max_iters must be an integer >= 1")
        object.__setattr__(self, "rrt_max_iters", int(self.rrt_max_iters))
        if isinstance(self.shortcut_iters, bool) or int(self.shortcut_iters) < 0:
            raise ValueError("shortcut_iters must be an integer >= 0")
        object.__setattr__(self, "shortcut_iters", int(self.shortcut_iters))
        if isinstance(self.nullspace_polish_iters, bool) or int(self.nullspace_polish_iters) < 0:
            raise ValueError("nullspace_polish_iters must be an integer >= 0")
        object.__setattr__(self, "nullspace_polish_iters", int(self.nullspace_polish_iters))
        if isinstance(self.max_ik_candidates, bool) or int(self.max_ik_candidates) < 1:
            raise ValueError("max_ik_candidates must be an integer >= 1")
        object.__setattr__(self, "max_ik_candidates", int(self.max_ik_candidates))
        if isinstance(self.rng_seed, bool):
            raise ValueError("rng_seed must be an integer")
        object.__setattr__(self, "rng_seed", int(self.rng_seed))


@dataclass(frozen=True)
class NaturalIKResult:
    """Result of collision-free natural-posture IK selection and nullspace polish."""

    success: bool
    q: np.ndarray
    joint_positions: dict[str, float]
    position_errors: dict[str, float]
    orientation_errors: dict[str, float]
    min_clearance_m: float
    in_collision: bool
    natural_cost: float
    candidates_evaluated: int
    solve_time_s: float
    message: str
    ik_result: IKResult | None = None
    collision_report: CollisionReport | None = None

    @property
    def max_position_error(self) -> float:
        return max(self.position_errors.values(), default=0.0)

    @property
    def max_orientation_error(self) -> float:
        return max(self.orientation_errors.values(), default=0.0)


@dataclass(frozen=True)
class MotionPlanResult:
    """End-to-end collision-free, C2 minimum-jerk motion planning result."""

    success: bool
    points: tuple[TrajectoryPoint, ...]
    waypoints: tuple[np.ndarray, ...]
    q_start: np.ndarray
    q_goal: np.ndarray
    duration_s: float
    dt: float
    detour_used: bool
    min_clearance_m: float
    in_collision: bool
    max_vel_ratio: float
    max_acc_ratio: float
    max_jerk_ratio: float
    solve_time_s: float
    message: str
    ik_results: tuple[NaturalIKResult, ...] = ()


def _minimum_jerk_basis(tau: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate minimum-jerk quintic U(tau) and its 1st, 2nd, 3rd derivatives on [0, 1]."""
    t = np.clip(tau, 0.0, 1.0)
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t
    u = 10.0 * t3 - 15.0 * t4 + 6.0 * t5
    u1 = 30.0 * t2 - 60.0 * t3 + 30.0 * t4
    u2 = 60.0 * t - 180.0 * t2 + 120.0 * t3
    u3 = 60.0 - 360.0 * t + 360.0 * t2
    return u, u1, u2, u3


def _build_corner_bspline(
    waypoints: Sequence[np.ndarray],
    scales: np.ndarray,
    corner_ratio: float,
) -> BSpline:
    """Build a C2 clamped cubic B-spline hugging the polyline with tunable corner rounding.

    Inserting control points at ``(1 - r) * q_i + r * q_{i-1}`` and
    ``(1 - r) * q_i + r * q_{i+1}`` around each interior waypoint guarantees:
    - Exact start/end interpolation (clamped endpoints).
    - Strict convex hull confinement (no limit overshoot).
    - Global C2 continuity with bounded piecewise-constant 3rd derivative.
    - Shrinking ``corner_ratio`` pulls the curve arbitrarily close to the polyline.
    """
    pts = [np.asarray(w, dtype=float) for w in waypoints]
    r = min(0.45, max(0.01, float(corner_ratio)))
    ctrl: list[np.ndarray] = [pts[0].copy()]
    for i in range(1, len(pts) - 1):
        p_prev = pts[i - 1]
        p_curr = pts[i]
        p_next = pts[i + 1]
        p_in = p_curr + r * (p_prev - p_curr)
        p_out = p_curr + r * (p_next - p_curr)
        if np.linalg.norm((p_in - ctrl[-1]) / scales) > 1e-7:
            ctrl.append(p_in)
        ctrl.append(p_curr.copy())
        if np.linalg.norm((p_out - p_next) / scales) > 1e-7:
            ctrl.append(p_out)
    ctrl.append(pts[-1].copy())

    # Cubic B-spline needs at least 4 control points.
    if len(ctrl) == 3:
        p0, p1, p2 = ctrl
        ctrl = [p0, 0.5 * (p0 + p1), p1, 0.5 * (p1 + p2), p2]
    elif len(ctrl) == 2:
        p0, p1 = ctrl
        ctrl = [p0, (2.0 * p0 + p1) / 3.0, (p0 + 2.0 * p1) / 3.0, p1]

    c_arr = np.asarray(ctrl, dtype=float)
    n_ctrl = c_arr.shape[0]
    diffs = np.diff(c_arr, axis=0) / scales[None, :]
    seg_lens = np.linalg.norm(diffs, axis=1)
    # Prevent duplicate knots on very short segments.
    seg_lens = np.maximum(seg_lens, 1e-6)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    u_ctrl = cum / cum[-1]

    # Clamped cubic knot vector using Greville averaging of control chord parameters.
    k = 3
    n_internal = n_ctrl - k - 1
    if n_internal > 0:
        internal = np.array(
            [float(np.mean(u_ctrl[j : j + k])) for j in range(1, n_internal + 1)],
            dtype=float,
        )
        # Ensure strictly increasing interior knots in (0, 1).
        for idx in range(internal.size):
            lo = 1e-6 if idx == 0 else internal[idx - 1] + 1e-6
            hi = 1.0 - 1e-6 * (internal.size - idx)
            internal[idx] = min(hi, max(lo, internal[idx]))
        knots = np.concatenate((np.zeros(k + 1), internal, np.ones(k + 1)))
    else:
        knots = np.concatenate((np.zeros(k + 1), np.ones(k + 1)))

    return BSpline(knots, c_arr, k)


class NaturalMotionPlanner:
    """Collision-free natural posture IK, Bi-RRT path planning, and C2 minimum-jerk trajectories."""

    def __init__(
        self,
        position_ik: GeneralPositionIK,
        collision_model: CollisionModel | None = None,
        config: NaturalMotionConfig | None = None,
        *,
        velocity_ik: GeneralVelocityIK | None = None,
        calibration: CalibrationProfile | None = None,
        mapping: JointMapping | None = None,
        control_spec: RobotControlSpec | None = None,
    ) -> None:
        self.position_ik = position_ik
        self.kinematics = position_ik.kinematics
        self.collision_model = collision_model
        self.config = config or NaturalMotionConfig()
        self.velocity_ik = velocity_ik
        self.calibration = calibration
        if (
            calibration is not None
            and calibration.config_fingerprint != self.kinematics.config_fingerprint()
        ):
            raise ValueError("CalibrationProfile config_fingerprint does not match RobotKinematics")

        self.control_spec = control_spec or (mapping.spec if mapping is not None else RobotControlSpec())
        self.mapping = mapping or JointMapping(self.kinematics, self.control_spec)
        self._effort_weights = self.infer_ergonomic_weights()
        self._joint_scales = np.where(
            self.kinematics.prismatic_mask,
            max(1e-3, float(self.position_ik.ik_config.prismatic_scale_m)),
            1.0,
        )

    def infer_ergonomic_weights(self) -> np.ndarray:
        """Infer ergonomic per-joint effort weights (heavier torso/proximal, lighter wrist)."""
        kin = self.kinematics
        nq = kin.nq
        weights = np.ones(nq, dtype=float)

        # Count how many end-effectors share each joint (shared => waist/torso/base).
        ee_counts: dict[str, int] = {}
        for jnames in kin.ee_joint_names.values():
            for jn in jnames:
                ee_counts[jn] = ee_counts.get(jn, 0) + 1

        chain_weights = np.zeros(nq, dtype=float)
        for jnames in kin.ee_joint_names.values():
            length = len(jnames)
            denom = max(1, length - 1)
            for k, jn in enumerate(jnames):
                idx = kin.joint_q_indices[jn]
                proximal_frac = 1.0 - (k / denom)
                # Smoothly weight shoulder (~2.0) heavier than wrist (~0.55).
                w_k = 0.55 + 1.45 * (proximal_frac ** 1.5)
                if w_k > chain_weights[idx]:
                    chain_weights[idx] = w_k

        for jn in kin.active_joint_names:
            idx = kin.joint_q_indices[jn]
            w = chain_weights[idx] if chain_weights[idx] > 0.0 else 1.0
            lower_name = jn.lower()
            if ee_counts.get(jn, 0) > 1:
                w = max(w, 3.0)
            if any(tok in lower_name for tok in _TORSO_TOKENS):
                w = max(w, 3.0)
            elif any(tok in lower_name for tok in _BASE_TOKENS):
                w = max(w, 2.6)
            elif any(tok in lower_name for tok in _SHOULDER_TOKENS):
                w = max(w, 1.8)
            elif any(tok in lower_name for tok in _WRIST_TOKENS):
                w = min(w, 0.75)
            weights[idx] = w

        if self.config.joint_effort_weights:
            for jn, val in self.config.joint_effort_weights.items():
                if jn not in kin.joint_q_indices:
                    raise ValueError(f"joint_effort_weights references unknown active joint '{jn}'")
                weights[kin.joint_q_indices[jn]] = float(val)

        return weights

    def _effective_limits(self) -> tuple[np.ndarray, np.ndarray]:
        kin = self.kinematics
        lo = kin.lower_limits.copy()
        hi = kin.upper_limits.copy()
        lo[kin.continuous_mask] = -math.inf
        hi[kin.continuous_mask] = math.inf
        for jname, (s_lo, s_hi) in self.control_spec.position_limits.items():
            if jname in kin.joint_q_indices:
                idx = kin.joint_q_indices[jname]
                lo[idx] = max(lo[idx], float(s_lo))
                hi[idx] = min(hi[idx], float(s_hi))
        return lo, hi

    def _parse_q(
        self,
        q: Sequence[float] | np.ndarray | Mapping[str, float] | None,
        *,
        name: str = "q",
    ) -> np.ndarray:
        kin = self.kinematics
        lo, hi = self._effective_limits()
        if q is None:
            return np.clip(kin.nominal_q.copy(), lo, hi)
        if isinstance(q, Mapping):
            arr = kin.q_from_dict(q, require_all=False)
        else:
            arr = np.asarray(q, dtype=float).reshape(-1)
            if arr.shape != (kin.nq,) or not np.isfinite(arr).all():
                raise ValueError(f"{name} must be a finite vector of length {kin.nq}")
        return np.clip(arr, lo, hi)

    def _full_turn_mask(self) -> np.ndarray:
        kin = self.kinematics
        if not self.position_ik.ik_config.wrap_full_turn_joints:
            return np.zeros(kin.nq, dtype=bool)
        lo, hi = self._effective_limits()
        return (~kin.continuous_mask) & kin.revolute_mask & (hi - lo >= math.tau - 1e-6)

    def _unwrap_toward(self, q: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
        kin = self.kinematics
        full_turn = self._full_turn_mask()
        if not (np.any(kin.continuous_mask) or np.any(full_turn)):
            return q.copy()
        out = q.copy()
        for j in np.flatnonzero(kin.continuous_mask):
            out[j] = q_ref[j] + math.remainder(out[j] - q_ref[j], math.tau)
        if np.any(full_turn):
            lo, hi = self._effective_limits()
            for j in np.flatnonzero(full_turn):
                cand = q_ref[j] + math.remainder(out[j] - q_ref[j], math.tau)
                if cand < lo[j] and cand + math.tau <= hi[j]:
                    cand += math.tau
                elif cand > hi[j] and cand - math.tau >= lo[j]:
                    cand -= math.tau
                if lo[j] <= cand <= hi[j]:
                    out[j] = cand
        return out

    def _joint_delta(self, q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
        diff = q_a - q_b
        kin = self.kinematics
        full_turn = self._full_turn_mask()
        if np.any(kin.continuous_mask) or np.any(full_turn):
            diff = diff.copy()
            for j in np.flatnonzero(kin.continuous_mask):
                diff[j] = math.remainder(diff[j], math.tau)
            if np.any(full_turn):
                lo, hi = self._effective_limits()
                for j in np.flatnonzero(full_turn):
                    # Only report wrapped mod-2pi distance when the shifted branch is reachable inside limits.
                    cand = q_b[j] + math.remainder(q_a[j] - q_b[j], math.tau)
                    if lo[j] <= cand <= hi[j]:
                        diff[j] = cand - q_b[j]
        return diff / self._joint_scales

    def _resolve_dynamic_limits(
        self,
        max_vel: float | Mapping[str, float] | np.ndarray | Sequence[float] | None = None,
        max_acc: float | Mapping[str, float] | np.ndarray | Sequence[float] | None = None,
        max_jerk: float | Mapping[str, float] | np.ndarray | Sequence[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        kin = self.kinematics
        cfg = self.config
        spec = self.control_spec
        nq = kin.nq

        def _resolve_one(
            override: float | Mapping[str, float] | np.ndarray | Sequence[float] | None,
            cfg_val: float | Mapping[str, float] | None,
            spec_map: Mapping[str, float],
            urdf_vec: np.ndarray | None,
            def_rev: float,
            def_pris: float,
            vel_scale: float,
            label: str,
        ) -> np.ndarray:
            if override is not None and not isinstance(override, (Mapping, Real, bool)):
                arr = np.asarray(override, dtype=float).reshape(-1)
                if arr.shape != (nq,) or not np.isfinite(arr).all() or np.any(arr <= 0.0):
                    raise ValueError(f"{label} sequence must contain {nq} positive finite numbers")
                return arr

            out = np.empty(nq, dtype=float)
            src = override if override is not None else cfg_val
            for jname in kin.active_joint_names:
                idx = kin.joint_q_indices[jname]
                is_rev = bool(kin.revolute_mask[idx])
                if isinstance(src, Mapping) and jname in src:
                    out[idx] = _check_positive_finite(src[jname], f"{label}['{jname}']")
                elif src is not None and not isinstance(src, Mapping):
                    out[idx] = _check_positive_finite(src, label)
                elif jname in spec_map:
                    out[idx] = float(spec_map[jname]) * vel_scale
                elif urdf_vec is not None and math.isfinite(float(urdf_vec[idx])) and float(urdf_vec[idx]) > 0.0:
                    out[idx] = min(float(urdf_vec[idx]), def_rev if is_rev else def_pris) * vel_scale
                else:
                    out[idx] = (def_rev if is_rev else def_pris) * vel_scale
            return out

        v_lim = _resolve_one(
            max_vel,
            cfg.max_joint_vel,
            spec.max_joint_velocities,
            kin.velocity_limits,
            min(cfg.default_max_vel_rad_s, spec.default_max_velocity_rad_s),
            min(cfg.default_max_vel_m_s, spec.default_max_linear_velocity_m_s),
            spec.velocity_scale,
            "max_vel",
        )
        a_lim = _resolve_one(
            max_acc,
            cfg.max_joint_acc,
            spec.max_joint_accelerations,
            None,
            min(cfg.default_max_acc_rad_s2, spec.default_max_acceleration_rad_s2),
            min(cfg.default_max_acc_m_s2, spec.default_max_linear_acceleration_m_s2),
            1.0,
            "max_acc",
        )
        spec_def_j_rev = (
            min(cfg.default_max_jerk_rad_s3, spec.default_max_jerk_rad_s3)
            if spec.default_max_jerk_rad_s3 is not None
            else cfg.default_max_jerk_rad_s3
        )
        spec_def_j_pris = (
            min(cfg.default_max_jerk_m_s3, spec.default_max_linear_jerk_m_s3)
            if spec.default_max_linear_jerk_m_s3 is not None
            else cfg.default_max_jerk_m_s3
        )
        j_lim = _resolve_one(
            max_jerk,
            cfg.max_joint_jerk,
            spec.max_joint_jerks,
            None,
            spec_def_j_rev,
            spec_def_j_pris,
            1.0,
            "max_jerk",
        )
        return v_lim, a_lim, j_lim

    # ------------------------------------------------------------------
    # 1. Natural Posture Collision-Free IK
    # ------------------------------------------------------------------

    def _manipulability_cost(
        self,
        q_actual: np.ndarray,
        target_poses: Mapping[str, Pose],
        task_specs: Mapping[str, Any],
    ) -> float:
        """Singularity-avoidance cost from smallest singular value of active task Jacobians."""
        kin = self.kinematics
        data = kin.get_data()
        cost = 0.0
        n_groups = 0
        for group in kin.ee_groups:
            group_targets = {n: target_poses[n] for n in group if n in target_poses}
            if not group_targets:
                continue
            q_idx, v_idx = self.position_ik._group_joint_indices(tuple(group_targets))
            _, j_mat, _, _, _ = self.position_ik._eval_group_errors(
                q_actual,
                group_targets,
                data,
                compute_jacobians=True,
                v_indices=v_idx,
                need_residual=False,
                task_specs=task_specs,
            )
            if j_mat is None or j_mat.size == 0:
                continue
            j_scales = self._joint_scales[q_idx]
            j_s = j_mat * j_scales[None, :]
            svals = np.linalg.svd(j_s, compute_uv=False)
            s_min = float(svals[-1]) if svals.size > 0 else 0.0
            # Normalized inverse minimum singular value: small near well-conditioned poses, spikes at singularities.
            cost += max(0.0, (1.0 / (s_min + 0.05)) - (1.0 / 1.05))
            n_groups += 1
        return cost / max(1, n_groups)

    def _score_candidate(
        self,
        q_actual: np.ndarray,
        q_init_actual: np.ndarray,
        active_idx: np.ndarray,
        target_poses: Mapping[str, Pose],
        task_specs: Mapping[str, Any],
        *,
        use_collision: bool,
        eff_margin: float,
    ) -> tuple[float, CollisionReport | None]:
        """Compute lower-is-better human-like natural posture score."""
        cfg = self.config
        kin = self.kinematics
        w_act = self._effort_weights[active_idx]
        denom = max(1.0, float(np.sum(w_act)))

        # 1. Weighted continuity from current posture (proximal/waist heavier than distal wrist).
        dq_init = self._joint_delta(q_actual, q_init_actual)[active_idx]
        cost_cont = float(np.dot(w_act, dq_init * dq_init)) / denom

        # 2. Ergonomic nominal rest-posture preference.
        dq_nom = self._joint_delta(q_actual, kin.nominal_q)[active_idx]
        cost_posture = float(np.dot(w_act, dq_nom * dq_nom)) / denom

        # 3. Body & obstacle clearance preference.
        report: CollisionReport | None = None
        cost_clear = 0.0
        if use_collision and self.collision_model is not None:
            report = self.collision_model.check(q_actual, margin=eff_margin)
            d_min = float(report.min_clearance_m)
            d_infl = max(eff_margin + 1e-3, cfg.clearance_influence_m)
            if d_min < d_infl:
                shortfall = (d_infl - d_min) / (d_infl - eff_margin)
                cost_clear = shortfall * shortfall
            else:
                cost_clear = -0.1 * math.tanh((d_min - d_infl) / max(0.05, d_infl))

        # 4. Manipulability / singularity avoidance.
        cost_manip = (
            self._manipulability_cost(q_actual, target_poses, task_specs)
            if cfg.manipulability_weight > 0.0
            else 0.0
        )

        # 5. Joint limit margin (discourage hugging hard stops).
        cost_limit = 0.0
        if cfg.limit_margin_weight > 0.0:
            lo, hi = self._effective_limits()
            penalties: list[float] = []
            for idx in active_idx:
                if kin.continuous_mask[idx]:
                    continue
                span = float(hi[idx] - lo[idx])
                if not math.isfinite(span) or span <= 1e-6:
                    continue
                margin_frac = min(float(q_actual[idx] - lo[idx]), float(hi[idx] - q_actual[idx])) / (0.5 * span)
                if margin_frac < 0.15:
                    pen = (0.15 - max(0.0, margin_frac)) / 0.15
                    penalties.append(pen * pen)
            if penalties:
                cost_limit = float(np.mean(penalties))

        total = (
            cfg.continuity_weight * cost_cont
            + cfg.posture_weight * cost_posture
            + cfg.clearance_weight * cost_clear
            + cfg.manipulability_weight * cost_manip
            + cfg.limit_margin_weight * cost_limit
        )
        return float(total), report

    def _project_to_task(
        self,
        q_start: np.ndarray,
        target_poses: Mapping[str, Pose],
        task_specs: Mapping[str, Any],
        active_groups: Sequence[tuple[dict[str, Pose], np.ndarray, np.ndarray]],
        lo: np.ndarray,
        hi: np.ndarray,
        *,
        max_iters: int = 4,
    ) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
        """Run fast Gauss-Newton projection steps to maintain sub-0.2mm TCP accuracy."""
        kin = self.kinematics
        data = kin.get_data()
        q = np.clip(q_start.copy(), lo, hi)
        pos_errs: dict[str, float] = {}
        ori_errs: dict[str, float] = {}
        for group_targets, q_idx, v_idx in active_groups:
            for _ in range(max_iters):
                r_vec, j_mat, pe, oe, _ = self.position_ik._eval_group_errors(
                    q,
                    group_targets,
                    data,
                    compute_jacobians=True,
                    v_indices=v_idx,
                    need_residual=True,
                    task_specs=task_specs,
                )
                pos_errs.update(pe)
                ori_errs.update(oe)
                if j_mat is None or r_vec.size == 0:
                    break
                if (
                    max(pe.values(), default=0.0) < 5e-5
                    and max(oe.values(), default=0.0) < 5e-5
                ):
                    break
                h = j_mat.T @ j_mat + 1e-6 * np.eye(j_mat.shape[1], dtype=float)
                rhs = j_mat.T @ r_vec
                try:
                    dq_g = np.linalg.solve(h, rhs)
                except np.linalg.LinAlgError:
                    break
                step_norm = float(np.max(np.abs(dq_g / self._joint_scales[q_idx])))
                if step_norm > 0.25:
                    dq_g *= 0.25 / step_norm
                q[q_idx] = np.clip(q[q_idx] + dq_g, lo[q_idx], hi[q_idx])
            # Final error evaluation after update.
            _, _, pe, oe, _ = self.position_ik._eval_group_errors(
                q,
                group_targets,
                data,
                compute_jacobians=False,
                v_indices=v_idx,
                need_residual=False,
                task_specs=task_specs,
            )
            pos_errs.update(pe)
            ori_errs.update(oe)
        return q, pos_errs, ori_errs

    def _nullspace_polish(
        self,
        q_actual: np.ndarray,
        q_init_actual: np.ndarray,
        target_poses: Mapping[str, Pose],
        task_specs: Mapping[str, Any],
        active_groups: Sequence[tuple[dict[str, Pose], np.ndarray, np.ndarray]],
        active_idx: np.ndarray,
        *,
        use_collision: bool,
        eff_margin: float,
        pos_tol: float,
        ori_tol: float,
        recover_collision: bool = False,
    ) -> tuple[np.ndarray, dict[str, float], dict[str, float], float, CollisionReport | None]:
        """Polish winning candidate in the exact task nullspace for clearance and natural posture."""
        cfg = self.config
        kin = self.kinematics
        lo, hi = self._effective_limits()
        data = kin.get_data()

        q_best = q_actual.copy()
        best_cost, best_report = self._score_candidate(
            q_best,
            q_init_actual,
            active_idx,
            target_poses,
            task_specs,
            use_collision=use_collision,
            eff_margin=eff_margin,
        )
        # Evaluate initial exact errors.
        best_pe: dict[str, float] = {}
        best_oe: dict[str, float] = {}
        for group_targets, _, v_idx in active_groups:
            _, _, pe, oe, _ = self.position_ik._eval_group_errors(
                q_best,
                group_targets,
                data,
                compute_jacobians=False,
                v_indices=v_idx,
                need_residual=False,
                task_specs=task_specs,
            )
            best_pe.update(pe)
            best_oe.update(oe)

        # Keep TCP accuracy strictly bounded (<= 0.2 mm when pos_tol permits).
        strict_pos_tol = min(pos_tol, max(2e-4, max(best_pe.values(), default=0.0) * 1.5 + 1e-5))
        strict_ori_tol = min(ori_tol, max(5e-4, max(best_oe.values(), default=0.0) * 1.5 + 1e-5))

        if cfg.nullspace_polish_iters <= 0:
            return q_best, best_pe, best_oe, best_cost, best_report

        d_infl = max(eff_margin + 0.02, cfg.clearance_influence_m)
        for _ in range(cfg.nullspace_polish_iters):
            # Build joint-space gradient: collision repulsion + mild ergonomic posture pull.
            grad = np.zeros(kin.nq, dtype=float)
            if use_collision and self.collision_model is not None:
                grad += self.collision_model.repulsion_gradient(
                    q_best,
                    influence_distance_m=d_infl,
                    gain=3.0 if recover_collision else 2.0,
                )
            if not recover_collision:
                w = self._effort_weights
                grad -= 0.25 * cfg.posture_weight * w * self._joint_delta(q_best, kin.nominal_q) / self._joint_scales
                grad -= 0.10 * cfg.continuity_weight * w * self._joint_delta(q_best, q_init_actual) / self._joint_scales

            # Project gradient onto exact nullspace of each active EE group.
            dq_null = np.zeros(kin.nq, dtype=float)
            has_nullspace = False
            for group_targets, q_idx, v_idx in active_groups:
                _, j_mat, _, _, _ = self.position_ik._eval_group_errors(
                    q_best,
                    group_targets,
                    data,
                    compute_jacobians=True,
                    v_indices=v_idx,
                    need_residual=False,
                    task_specs=task_specs,
                )
                if j_mat is None or j_mat.shape[0] >= j_mat.shape[1]:
                    continue
                j_scales = self._joint_scales[q_idx]
                j_s = j_mat * j_scales[None, :]
                _, s, vt = np.linalg.svd(j_s, full_matrices=False)
                j_norm = float(s[0]) if s.size > 0 else 0.0
                rank_tol = np.finfo(float).eps * max(j_s.shape) * j_norm
                row_space = vt[s > rank_tol]
                if row_space.shape[0] >= q_idx.size:
                    continue
                has_nullspace = True
                g_sub = grad[q_idx] / j_scales
                g_null = g_sub - row_space.T @ (row_space @ g_sub)
                dq_null[q_idx] = j_scales * g_null

            if not has_nullspace:
                break

            scaled_norm = float(np.linalg.norm(dq_null[active_idx] / self._joint_scales[active_idx]))
            if scaled_norm <= 1e-6:
                break
            step_scale = min(1.0, cfg.nullspace_step_size / scaled_norm)
            dq_step = dq_null * step_scale

            improved = False
            for alpha in (1.0, 0.5, 0.25):
                q_cand = np.clip(q_best + alpha * dq_step, lo, hi)
                q_cand, pe_c, oe_c = self._project_to_task(
                    q_cand, target_poses, task_specs, active_groups, lo, hi, max_iters=3
                )
                # Enforce strict TCP accuracy.
                tol_ok = True
                for name in target_poses:
                    spec = task_specs[name]
                    if spec.pos_active and pe_c[name] > strict_pos_tol:
                        tol_ok = False
                        break
                    if spec.ori_active and oe_c[name] > strict_ori_tol:
                        tol_ok = False
                        break
                if not tol_ok:
                    continue

                cand_cost, cand_report = self._score_candidate(
                    q_cand,
                    q_init_actual,
                    active_idx,
                    target_poses,
                    task_specs,
                    use_collision=use_collision,
                    eff_margin=eff_margin,
                )
                if use_collision and cand_report is not None:
                    if recover_collision:
                        prev_d = best_report.min_clearance_m if best_report is not None else -math.inf
                        if cand_report.min_clearance_m > prev_d + 1e-5:
                            q_best = q_cand
                            best_pe, best_oe = pe_c, oe_c
                            best_cost, best_report = cand_cost, cand_report
                            improved = True
                            if not cand_report.in_collision:
                                recover_collision = False
                            break
                    else:
                        if cand_report.in_collision:
                            continue
                        if cand_cost < best_cost - 1e-5:
                            q_best = q_cand
                            best_pe, best_oe = pe_c, oe_c
                            best_cost, best_report = cand_cost, cand_report
                            improved = True
                            break
                elif cand_cost < best_cost - 1e-5:
                    q_best = q_cand
                    best_pe, best_oe = pe_c, oe_c
                    best_cost, best_report = cand_cost, cand_report
                    improved = True
                    break

            if not improved:
                break

        return q_best, best_pe, best_oe, best_cost, best_report

    def solve_natural_ik(
        self,
        targets: Mapping[str, Any],
        *,
        q_init: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        check_collision: bool = True,
        margin: float | None = None,
        max_candidates: int | None = None,
        **solver_kwargs: Any,
    ) -> NaturalIKResult:
        """Solve collision-free IK and select/polish the most natural human-like posture."""
        t0 = time.perf_counter()
        kin = self.kinematics
        cfg = self.config
        use_collision = bool(check_collision and self.collision_model is not None)
        eff_margin = cfg.collision_margin_m if margin is None else _check_nonnegative_finite(margin, "margin")
        n_cands = cfg.max_ik_candidates if max_candidates is None else max(1, int(max_candidates))

        target_poses = self.position_ik._normalize_targets(targets)
        task_mode = solver_kwargs.get("task_mode")
        task_weights = solver_kwargs.get("task_weights")
        task_specs = self.position_ik._resolve_task_specs(
            tuple(target_poses.keys()), task_mode, task_weights
        )
        pos_tol = float(
            solver_kwargs.get("pos_tolerance") or self.position_ik.ik_config.pos_tolerance
        )
        ori_tol = float(
            solver_kwargs.get("ori_tolerance") or self.position_ik.ik_config.ori_tolerance
        )

        q_init_vec = self._parse_q(q_init, name="q_init")
        q_init_actual = (
            self.calibration.measured_to_actual_q(q_init_vec, kin)
            if self.calibration is not None
            else q_init_vec
        )
        eval_targets = (
            self.calibration.compensate_targets(target_poses)
            if self.calibration is not None
            else target_poses
        )

        active_groups: list[tuple[dict[str, Pose], np.ndarray, np.ndarray]] = []
        for group in kin.ee_groups:
            gt = {n: eval_targets[n] for n in group if n in eval_targets}
            if gt:
                q_idx, v_idx = self.position_ik._group_joint_indices(tuple(gt))
                active_groups.append((gt, q_idx, v_idx))
        active_idx = (
            active_groups[0][1]
            if len(active_groups) == 1
            else np.unique(np.concatenate([idx for _, idx, _ in active_groups]))
        )

        # Preserve caller validator while layering hard collision validation.
        user_validator = solver_kwargs.pop("validator", None)
        if use_collision and self.collision_model is not None:
            cm = self.collision_model

            def _combined_validator(q_cand: np.ndarray) -> bool:
                if not cm.is_collision_free(q_cand, margin=eff_margin):
                    return False
                return True if user_validator is None else bool(user_validator(q_cand))

            validator = _combined_validator
        else:
            validator = user_validator

        # Warm-start fast path for smooth streaming / tracking steps (e.g. 50Hz control):
        # if a single primary LM solve from q_init already converges with a small step,
        # comfortable joint-limit margin, and clearance beyond influence distance, skip
        # expensive multi-start diversity search and nullspace polish.
        fast_step_thresh = 0.18
        safe_clr_thresh = eff_margin + 0.015
        if max_candidates is None:
            fast_kwargs = dict(solver_kwargs)
            fast_kwargs["diversity"] = False
            fast_kwargs["max_restarts"] = 0
            fast_kwargs["max_candidates"] = 1
            fast_kwargs.setdefault("rng_seed", cfg.rng_seed)
            if self.calibration is not None:
                raw_fast = self.position_ik.solve_calibrated(
                    target_poses,
                    self.calibration,
                    q_init=q_init_vec,
                    validator=validator,
                    **fast_kwargs,
                )
            else:
                raw_fast = self.position_ik.solve(
                    target_poses,
                    q_init=q_init_vec,
                    validator=validator,
                    **fast_kwargs,
                )
            if raw_fast.success and np.isfinite(raw_fast.q).all():
                q_fast_act = (
                    self.calibration.measured_to_actual_q(raw_fast.q, kin)
                    if self.calibration is not None
                    else raw_fast.q.copy()
                )
                delta_fast = self._joint_delta(q_fast_act, q_init_actual)
                step_fast = float(np.max(np.abs(delta_fast[active_idx]))) if active_idx.size else 0.0
                if step_fast <= fast_step_thresh and raw_fast.min_limit_margin >= 0.15:
                    fast_clr = (
                        self.collision_model.min_clearance(q_fast_act)
                        if (use_collision and self.collision_model is not None)
                        else math.inf
                    )
                    if (not use_collision) or fast_clr >= safe_clr_thresh:
                        q_fast_out = raw_fast.q.copy()
                        if self.calibration is None:
                            lo_eff, hi_eff = self._effective_limits()
                            q_fast_out = np.clip(self._unwrap_toward(q_fast_out, q_init_vec), lo_eff, hi_eff)
                        fast_cost = cfg.continuity_weight * float(np.dot(delta_fast[active_idx], delta_fast[active_idx]))
                        return NaturalIKResult(
                            success=True,
                            q=q_fast_out,
                            joint_positions=kin.q_to_dict(q_fast_out),
                            position_errors=dict(raw_fast.position_errors),
                            orientation_errors=dict(raw_fast.orientation_errors),
                            min_clearance_m=float(fast_clr),
                            in_collision=False,
                            natural_cost=float(fast_cost),
                            candidates_evaluated=1,
                            solve_time_s=time.perf_counter() - t0,
                            message="converged (natural warm-start fast path)",
                            ik_result=raw_fast,
                            collision_report=None,
                        )

        call_kwargs = dict(solver_kwargs)
        call_kwargs["diversity"] = True
        call_kwargs["max_candidates"] = n_cands
        call_kwargs.setdefault("rng_seed", cfg.rng_seed)

        if self.calibration is not None:
            raw = self.position_ik.solve_calibrated(
                target_poses,
                self.calibration,
                q_init=q_init_vec,
                validator=validator,
                **call_kwargs,
            )
        else:
            raw = self.position_ik.solve(
                target_poses,
                q_init=q_init_vec,
                validator=validator,
                **call_kwargs,
            )

        candidates: list[IKCandidate] = list(raw.candidates) if raw.success else []

        # Recovery pass: if all raw IK candidates grazed the collision margin, try nullspace repulsion polish!
        recovered_candidates: list[tuple[np.ndarray, dict[str, float], dict[str, float], float, CollisionReport | None]] = []
        if not candidates and use_collision and self.collision_model is not None:
            fallback_kwargs = dict(call_kwargs)
            if self.calibration is not None:
                raw_unval = self.position_ik.solve_calibrated(
                    target_poses,
                    self.calibration,
                    q_init=q_init_vec,
                    validator=user_validator,
                    **fallback_kwargs,
                )
            else:
                raw_unval = self.position_ik.solve(
                    target_poses,
                    q_init=q_init_vec,
                    validator=user_validator,
                    **fallback_kwargs,
                )
            if raw_unval.success:
                for cand in raw_unval.candidates:
                    q_act = (
                        self.calibration.measured_to_actual_q(cand.q, kin)
                        if self.calibration is not None
                        else cand.q.copy()
                    )
                    q_pol, pe_p, oe_p, c_cost, c_rep = self._nullspace_polish(
                        q_act,
                        q_init_actual,
                        eval_targets,
                        task_specs,
                        active_groups,
                        active_idx,
                        use_collision=True,
                        eff_margin=eff_margin,
                        pos_tol=pos_tol,
                        ori_tol=ori_tol,
                        recover_collision=True,
                    )
                    if c_rep is not None and not c_rep.in_collision:
                        if user_validator is None or bool(user_validator(q_pol)):
                            recovered_candidates.append((q_pol, pe_p, oe_p, c_cost, c_rep))
                if not recovered_candidates:
                    raw = raw_unval

        if not candidates and not recovered_candidates:
            q_fail = (
                self.calibration.measured_to_actual_q(raw.q, kin)
                if self.calibration is not None
                else raw.q
            )
            rep_fail = (
                self.collision_model.check(q_fail, margin=eff_margin)
                if use_collision and self.collision_model is not None
                else None
            )
            return NaturalIKResult(
                success=False,
                q=raw.q.copy(),
                joint_positions=dict(raw.joint_positions),
                position_errors=dict(raw.position_errors),
                orientation_errors=dict(raw.orientation_errors),
                min_clearance_m=float(rep_fail.min_clearance_m) if rep_fail is not None else math.inf,
                in_collision=bool(rep_fail.in_collision) if rep_fail is not None else False,
                natural_cost=math.inf,
                candidates_evaluated=len(raw.candidates),
                solve_time_s=time.perf_counter() - t0,
                message=raw.message,
                ik_result=raw,
                collision_report=rep_fail,
            )

        if recovered_candidates:
            recovered_candidates.sort(key=lambda item: item[3])
            q_best_act, best_pe, best_oe, best_cost, best_rep = recovered_candidates[0]
            n_eval = len(recovered_candidates)
        else:
            scored: list[tuple[float, np.ndarray, IKCandidate, CollisionReport | None]] = []
            for cand in candidates:
                q_act = (
                    self.calibration.measured_to_actual_q(cand.q, kin)
                    if self.calibration is not None
                    else cand.q.copy()
                )
                score, rep = self._score_candidate(
                    q_act,
                    q_init_actual,
                    active_idx,
                    eval_targets,
                    task_specs,
                    use_collision=use_collision,
                    eff_margin=eff_margin,
                )
                if use_collision and rep is not None and rep.in_collision:
                    continue
                scored.append((score, q_act, cand, rep))

            if not scored:
                q_fail = (
                    self.calibration.measured_to_actual_q(raw.q, kin)
                    if self.calibration is not None
                    else raw.q
                )
                rep_fail = (
                    self.collision_model.check(q_fail, margin=eff_margin)
                    if use_collision and self.collision_model is not None
                    else None
                )
                return NaturalIKResult(
                    success=False,
                    q=raw.q.copy(),
                    joint_positions=dict(raw.joint_positions),
                    position_errors=dict(raw.position_errors),
                    orientation_errors=dict(raw.orientation_errors),
                    min_clearance_m=float(rep_fail.min_clearance_m) if rep_fail is not None else math.inf,
                    in_collision=bool(rep_fail.in_collision) if rep_fail is not None else False,
                    natural_cost=math.inf,
                    candidates_evaluated=len(candidates),
                    solve_time_s=time.perf_counter() - t0,
                    message="all IK candidates rejected by collision check",
                    ik_result=raw,
                    collision_report=rep_fail,
                )

            scored.sort(key=lambda item: item[0])
            _, q_win_act, _, _ = scored[0]
            n_eval = len(scored)

            # Nullspace collision-repulsion + posture polish on winning candidate.
            q_best_act, best_pe, best_oe, best_cost, best_rep = self._nullspace_polish(
                q_win_act,
                q_init_actual,
                eval_targets,
                task_specs,
                active_groups,
                active_idx,
                use_collision=use_collision,
                eff_margin=eff_margin,
                pos_tol=pos_tol,
                ori_tol=ori_tol,
                recover_collision=False,
            )
            if user_validator is not None and not bool(user_validator(q_best_act)):
                # Keep unpolished winner if custom validator rejects polished q.
                q_best_act = q_win_act
                best_cost, best_rep = scored[0][0], scored[0][3]
                best_pe = dict(scored[0][2].position_errors)
                best_oe = dict(scored[0][2].orientation_errors)

        q_out = (
            self.calibration.actual_to_command_q(q_best_act, kin)
            if self.calibration is not None
            else q_best_act.copy()
        )
        joint_pos = kin.q_to_dict(q_out)
        elapsed = time.perf_counter() - t0
        min_clear = float(best_rep.min_clearance_m) if best_rep is not None else math.inf
        in_coll = bool(best_rep.in_collision) if best_rep is not None else False
        polished_ik = IKResult(
            success=True,
            q=q_out.copy(),
            joint_positions=dict(joint_pos),
            position_errors=dict(best_pe),
            orientation_errors=dict(best_oe),
            iterations=raw.iterations,
            solve_time_s=elapsed,
            message="converged (natural posture)",
            min_limit_margin=raw.min_limit_margin,
            candidates=raw.candidates,
        )
        return NaturalIKResult(
            success=True,
            q=q_out,
            joint_positions=joint_pos,
            position_errors=dict(best_pe),
            orientation_errors=dict(best_oe),
            min_clearance_m=min_clear,
            in_collision=in_coll,
            natural_cost=float(best_cost),
            candidates_evaluated=n_eval,
            solve_time_s=elapsed,
            message="converged (natural collision-free posture)" if use_collision else "converged (natural posture)",
            ik_result=polished_ik,
            collision_report=best_rep,
        )

    # ------------------------------------------------------------------
    # 2. Collision-Free Path Planning (Fast Straight Check + Bi-RRT + Shortcutting)
    # ------------------------------------------------------------------

    def _active_planning_indices(self, q_start: np.ndarray, q_goal: np.ndarray) -> np.ndarray:
        """Return active chain joint indices for moving EEs so idle arms stay stationary."""
        kin = self.kinematics
        diff = np.abs(q_goal - q_start)
        moving = set(int(i) for i in np.flatnonzero(diff > 1e-5))
        if not moving:
            return np.arange(kin.nq, dtype=int)

        active: set[int] = set(moving)
        for ee_name, q_idx in kin.ee_q_indices.items():
            chain_set = set(int(i) for i in q_idx)
            if chain_set & moving:
                active.update(chain_set)
        return np.array(sorted(active), dtype=int)

    def _run_birrt(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        sample_idx: np.ndarray,
        *,
        eff_margin: float,
        max_iters: int,
        rng: np.random.Generator,
    ) -> list[np.ndarray] | None:
        """Deterministic Bi-RRT / RRT-Connect with bridge + repulsion clearance bias."""
        cm = self.collision_model
        assert cm is not None
        cfg = self.config
        kin = self.kinematics
        lo, hi = self._effective_limits()

        # Finite sampling bounds for active dimensions.
        samp_lo = lo[sample_idx].copy()
        samp_hi = hi[sample_idx].copy()
        for k, j in enumerate(sample_idx):
            if not math.isfinite(samp_lo[k]) or not math.isfinite(samp_hi[k]):
                lo_c = min(float(q_start[j]), float(q_goal[j])) - math.pi
                hi_c = max(float(q_start[j]), float(q_goal[j])) + math.pi
                samp_lo[k] = lo_c if not math.isfinite(samp_lo[k]) else max(samp_lo[k], lo_c)
                samp_hi[k] = hi_c if not math.isfinite(samp_hi[k]) else min(samp_hi[k], hi_c)

        scales = self._joint_scales[sample_idx]
        step_size = cfg.rrt_step_rad
        step_rad = cfg.path_check_step_rad
        step_m = cfg.path_check_step_m
        d_infl = max(eff_margin + 0.04, cfg.clearance_influence_m)

        # Trees stored as (nodes_list, parent_index_list) plus vectorized scaled sub-coord buffers.
        nodes_a: list[np.ndarray] = [q_start.copy()]
        parents_a: list[int] = [-1]
        nodes_b: list[np.ndarray] = [q_goal.copy()]
        parents_b: list[int] = [-1]

        inv_scales = 1.0 / scales
        init_cap = max(64, max_iters + 32)
        sub_a = np.empty((init_cap, sample_idx.size), dtype=float)
        sub_b = np.empty((init_cap, sample_idx.size), dtype=float)
        sub_a[0] = q_start[sample_idx] * inv_scales
        sub_b[0] = q_goal[sample_idx] * inv_scales
        count_a = 1
        count_b = 1

        q_mid = 0.5 * (q_start + q_goal)
        span_sub = np.maximum(0.6, np.abs(q_goal[sample_idx] - q_start[sample_idx]) * 0.75)

        def _dist(qa: np.ndarray, qb: np.ndarray) -> float:
            d = (qa[sample_idx] - qb[sample_idx]) * inv_scales
            return float(np.linalg.norm(d))

        def _append_sub(buf: np.ndarray, count: int, q_vec: np.ndarray) -> tuple[np.ndarray, int]:
            if count >= buf.shape[0]:
                grown = np.empty((buf.shape[0] * 2, buf.shape[1]), dtype=float)
                grown[:count] = buf[:count]
                buf = grown
            buf[count] = q_vec[sample_idx] * inv_scales
            return buf, count + 1

        def _nearest_index(sub_buf: np.ndarray, count: int, q_target: np.ndarray) -> int:
            t_scaled = q_target[sample_idx] * inv_scales
            diff = sub_buf[:count] - t_scaled
            d2 = np.einsum("ij,ij->i", diff, diff)
            return int(np.argmin(d2))

        def _steer(q_from: np.ndarray, q_to: np.ndarray) -> tuple[np.ndarray, bool]:
            diff_sub = (q_to[sample_idx] - q_from[sample_idx]) / scales
            dist = float(np.linalg.norm(diff_sub))
            if dist <= step_size:
                return q_to.copy(), True
            q_new = q_from.copy()
            q_new[sample_idx] = q_from[sample_idx] + (step_size / dist) * (q_to[sample_idx] - q_from[sample_idx])
            q_new[sample_idx] = np.clip(q_new[sample_idx], samp_lo, samp_hi)
            return q_new, False

        def _edge_valid(q0: np.ndarray, q1: np.ndarray) -> bool:
            return cm.is_path_collision_free(
                [q0, q1],
                margin=eff_margin,
                max_step_rad=step_rad,
                max_step_m=step_m,
            )

        def _sample_q(goal_tree_nodes: Sequence[np.ndarray]) -> np.ndarray:
            u = float(rng.random())
            if u < cfg.rrt_goal_bias:
                return goal_tree_nodes[int(rng.integers(0, len(goal_tree_nodes)))].copy()
            q_rand = q_start.copy()
            if u < cfg.rrt_goal_bias + 0.18:
                # Clearance-biased repulsion sample off the direct colliding segment.
                alpha = float(rng.uniform(0.15, 0.85))
                q_seed = q_start + alpha * (q_goal - q_start)
                # Add small transverse jitter before repulsion push.
                q_seed[sample_idx] = np.clip(
                    q_seed[sample_idx] + rng.normal(0.0, 0.25, size=sample_idx.size) * scales,
                    samp_lo,
                    samp_hi,
                )
                for _ in range(4):
                    if cm.is_collision_free(q_seed, margin=eff_margin):
                        break
                    g = cm.repulsion_gradient(q_seed, influence_distance_m=d_infl, gain=2.5)
                    g_sub = g[sample_idx] / scales
                    g_norm = float(np.linalg.norm(g_sub))
                    if g_norm <= 1e-8:
                        break
                    q_seed[sample_idx] = np.clip(
                        q_seed[sample_idx] + (0.35 / g_norm) * g[sample_idx],
                        samp_lo,
                        samp_hi,
                    )
                return q_seed
            if u < cfg.rrt_goal_bias + 0.50:
                # Gaussian bridge sampling around start-goal corridor.
                q_rand[sample_idx] = np.clip(
                    q_mid[sample_idx] + rng.normal(0.0, 1.0, size=sample_idx.size) * span_sub,
                    samp_lo,
                    samp_hi,
                )
                return q_rand
            # Uniform sampling in active joint box.
            q_rand[sample_idx] = rng.uniform(samp_lo, samp_hi)
            return q_rand

        def _extract_path(
            na: Sequence[np.ndarray],
            pa: Sequence[int],
            idx_a: int,
            nb: Sequence[np.ndarray],
            pb: Sequence[int],
            idx_b: int,
            swapped: bool,
        ) -> list[np.ndarray]:
            path_a: list[np.ndarray] = []
            cur = idx_a
            while cur != -1:
                path_a.append(na[cur].copy())
                cur = pa[cur]
            path_a.reverse()

            path_b: list[np.ndarray] = []
            cur = idx_b
            while cur != -1:
                path_b.append(nb[cur].copy())
                cur = pb[cur]

            if _dist(path_a[-1], path_b[0]) < 1e-6:
                full = path_a + path_b[1:]
            else:
                full = path_a + path_b
            if swapped:
                full.reverse()
            return full

        swapped = False
        for _ in range(max_iters):
            q_rand = _sample_q(nodes_b)
            near_a = _nearest_index(sub_a, count_a, q_rand)
            q_new, _ = _steer(nodes_a[near_a], q_rand)

            if _edge_valid(nodes_a[near_a], q_new):
                idx_a = len(nodes_a)
                nodes_a.append(q_new)
                parents_a.append(near_a)
                sub_a, count_a = _append_sub(sub_a, count_a, q_new)

                # RRT-Connect greedy connect from tree B toward q_new.
                near_b = _nearest_index(sub_b, count_b, q_new)
                cur_b_idx = near_b
                for _ in range(32):
                    q_step, reached = _steer(nodes_b[cur_b_idx], q_new)
                    if not _edge_valid(nodes_b[cur_b_idx], q_step):
                        break
                    new_b_idx = len(nodes_b)
                    nodes_b.append(q_step)
                    parents_b.append(cur_b_idx)
                    sub_b, count_b = _append_sub(sub_b, count_b, q_step)
                    cur_b_idx = new_b_idx
                    if reached:
                        return _extract_path(
                            nodes_a, parents_a, idx_a, nodes_b, parents_b, cur_b_idx, swapped
                        )

            # Alternate trees for balanced bidirectional growth.
            nodes_a, nodes_b = nodes_b, nodes_a
            parents_a, parents_b = parents_b, parents_a
            sub_a, sub_b = sub_b, sub_a
            count_a, count_b = count_b, count_a
            swapped = not swapped

        return None

    def _shortcut_path(
        self,
        path: list[np.ndarray],
        *,
        eff_margin: float,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        """Eliminate jagged RRT kinks via greedy pruning + randomized arc-length shortcutting."""
        cm = self.collision_model
        assert cm is not None
        cfg = self.config
        scales = self._joint_scales
        step_rad = cfg.path_check_step_rad
        step_m = cfg.path_check_step_m

        def _seg_len(qa: np.ndarray, qb: np.ndarray) -> float:
            return float(np.linalg.norm((qb - qa) / scales))

        def _valid(qa: np.ndarray, qb: np.ndarray) -> bool:
            return cm.is_path_collision_free(
                [qa, qb],
                margin=eff_margin,
                max_step_rad=step_rad,
                max_step_m=step_m,
            )

        # Pass 1: Deterministic greedy shortcut from start to farthest visible vertex.
        pruned: list[np.ndarray] = [path[0].copy()]
        i = 0
        n = len(path)
        while i < n - 1:
            jumped = False
            for j in range(n - 1, i + 1, -1):
                if _valid(path[i], path[j]):
                    pruned.append(path[j].copy())
                    i = j
                    jumped = True
                    break
            if not jumped:
                i += 1
                pruned.append(path[i].copy())

        if len(pruned) <= 2 or cfg.shortcut_iters <= 0:
            return pruned

        # Pass 2: Randomized continuous arc-length shortcutting.
        cur = pruned
        for _ in range(cfg.shortcut_iters):
            if len(cur) <= 2:
                break
            seg_lens = np.array([_seg_len(cur[k], cur[k + 1]) for k in range(len(cur) - 1)], dtype=float)
            cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
            total_len = float(cum[-1])
            if total_len <= 1e-6:
                break
            s1, s2 = sorted((float(rng.uniform(0.0, total_len)), float(rng.uniform(0.0, total_len))))
            if s2 - s1 < 1e-3 * total_len:
                continue

            i1 = int(np.searchsorted(cum, s1, side="right")) - 1
            i1 = min(max(0, i1), len(cur) - 2)
            i2 = int(np.searchsorted(cum, s2, side="right")) - 1
            i2 = min(max(0, i2), len(cur) - 2)
            if i1 == i2:
                continue

            a1 = (s1 - cum[i1]) / max(1e-12, seg_lens[i1])
            a2 = (s2 - cum[i2]) / max(1e-12, seg_lens[i2])
            q1 = cur[i1] + a1 * (cur[i1 + 1] - cur[i1])
            q2 = cur[i2] + a2 * (cur[i2 + 1] - cur[i2])

            old_dist = s2 - s1
            new_dist = _seg_len(q1, q2)
            if new_dist >= old_dist - 1e-4:
                continue

            if _valid(q1, q2):
                new_path = cur[: i1 + 1]
                if _seg_len(new_path[-1], q1) > 1e-4:
                    new_path.append(q1)
                if _seg_len(new_path[-1], q2) > 1e-4:
                    new_path.append(q2)
                tail = cur[i2 + 1 :]
                if tail and _seg_len(new_path[-1], tail[0]) <= 1e-4:
                    tail = tail[1:]
                new_path.extend(tail)
                cur = new_path

        # Final greedy cleanup pass to remove any redundant vertices.
        cleaned: list[np.ndarray] = [cur[0].copy()]
        i = 0
        m = len(cur)
        while i < m - 1:
            jumped = False
            for j in range(m - 1, i + 1, -1):
                if _valid(cur[i], cur[j]):
                    cleaned.append(cur[j].copy())
                    i = j
                    jumped = True
                    break
            if not jumped:
                i += 1
                cleaned.append(cur[i].copy())
        return cleaned

    def plan_collision_free_path(
        self,
        q_start: Sequence[float] | np.ndarray | Mapping[str, float],
        q_goal: Sequence[float] | np.ndarray | Mapping[str, float],
        *,
        check_collision: bool = True,
        margin: float | None = None,
        rng_seed: int | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Find a collision-free joint-space polyline from q_start to q_goal.

        Fast path (< 0.5 ms): returns ``(q_start, q_goal)`` directly when the
        straight joint-space segment is collision-free. Otherwise runs seeded
        Bi-RRT / RRT-Connect followed by greedy + randomized shortcutting.
        Returns ``()`` if either endpoint is colliding or planning fails.
        """
        qs = self._parse_q(q_start, name="q_start")
        qg = self._unwrap_toward(self._parse_q(q_goal, name="q_goal"), qs)

        if not check_collision or self.collision_model is None:
            return (qs, qg)

        cfg = self.config
        eff_margin = cfg.collision_margin_m if margin is None else _check_nonnegative_finite(margin, "margin")
        cm = self.collision_model

        if not cm.is_collision_free(qs, margin=eff_margin) or not cm.is_collision_free(qg, margin=eff_margin):
            return ()

        # Fast straight-line segment check (use fine step to prevent chord-dip surprises).
        if cm.is_path_collision_free(
            [qs, qg],
            margin=eff_margin,
            max_step_rad=min(0.03, cfg.path_check_step_rad),
            max_step_m=min(0.015, cfg.path_check_step_m),
        ):
            return (qs, qg)

        # Add a small interior discretization safety buffer (up to 3 mm, capped by endpoint clearance)
        # so dense trajectory resampling and smooth spline blending stay strictly >= eff_margin.
        end_clear = min(cm.min_clearance(qs), cm.min_clearance(qg))
        interior_buf = min(0.003, max(0.0, 0.5 * (end_clear - eff_margin)))
        plan_margin = eff_margin + interior_buf

        seed = cfg.rng_seed if rng_seed is None else int(rng_seed)
        rng = np.random.default_rng(seed)

        # Phase 1: Plan in moving EE chains' subspace so idle arms remain stationary.
        active_idx = self._active_planning_indices(qs, qg)
        raw_path: list[np.ndarray] | None = None
        for try_margin in ((plan_margin, eff_margin) if interior_buf > 1e-6 else (eff_margin,)):
            if active_idx.size < self.kinematics.nq:
                phase1_iters = max(100, int(cfg.rrt_max_iters * 0.7))
                raw_path = self._run_birrt(
                    qs, qg, active_idx, eff_margin=try_margin, max_iters=phase1_iters, rng=rng
                )
                if raw_path is None:
                    # Phase 2: Fall back to full joint space (e.g. idle arm blocking active arm).
                    all_idx = np.arange(self.kinematics.nq, dtype=int)
                    raw_path = self._run_birrt(
                        qs, qg, all_idx, eff_margin=try_margin, max_iters=cfg.rrt_max_iters, rng=rng
                    )
            else:
                raw_path = self._run_birrt(
                    qs, qg, active_idx, eff_margin=try_margin, max_iters=cfg.rrt_max_iters, rng=rng
                )
            if raw_path is not None:
                smooth_path = self._shortcut_path(raw_path, eff_margin=try_margin, rng=rng)
                return tuple(w.copy() for w in smooth_path)

        return ()

    # ------------------------------------------------------------------
    # 3. C2 Minimum-Jerk Trajectory Parameterization
    # ------------------------------------------------------------------

    def _make_trajectory_point(
        self,
        t_val: float,
        q_v: np.ndarray,
        qd_v: np.ndarray,
        qdd_v: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> TrajectoryPoint:
        q_safe = np.clip(q_v, lo, hi)
        pos_d = self.kinematics.q_to_dict(q_safe)
        vel_d = self.kinematics.q_to_dict(qd_v)
        acc_d = self.kinematics.q_to_dict(qdd_v)
        drv_p = self.mapping.urdf_to_driver_positions(q_safe)
        drv_v = self.mapping.urdf_to_driver_velocities(qd_v)
        drv_a = self.mapping.urdf_to_driver_rates(qdd_v)
        _, by_name, by_motor, drv_groups = self.mapping.format_driver_payload(drv_p)
        return TrajectoryPoint(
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

    def _sample_single_quintic(
        self,
        q0: np.ndarray,
        q1: np.ndarray,
        *,
        dt: float,
        v_lim: np.ndarray,
        a_lim: np.ndarray,
        j_lim: np.ndarray,
        t_offset: float,
        lo: np.ndarray,
        hi: np.ndarray,
        include_start: bool = True,
    ) -> list[TrajectoryPoint]:
        delta = q1 - q0
        abs_d = np.abs(delta)
        zeros = np.zeros(self.kinematics.nq, dtype=float)
        if float(np.max(abs_d)) <= 1e-12:
            if include_start:
                return [self._make_trajectory_point(t_offset, q0, zeros, zeros, lo, hi)]
            return []

        t_v = float(np.max(1.875 * abs_d / v_lim))
        t_a = float(np.max(np.sqrt((10.0 / math.sqrt(3.0)) * abs_d / a_lim)))
        t_j = float(np.max(np.cbrt(60.0 * abs_d / j_lim)))
        dur = max(t_v, t_a, t_j, dt)
        n_steps = max(1, int(math.ceil(dur / dt - 1e-12)))
        seg_dur = n_steps * dt

        pts: list[TrajectoryPoint] = []
        start_k = 0 if include_start else 1
        tau = np.arange(start_k, n_steps + 1, dtype=float) / n_steps
        u, u1, u2, _ = _minimum_jerk_basis(tau)
        for idx, k in enumerate(range(start_k, n_steps + 1)):
            if k == 0:
                q_t, qd_t, qdd_t = q0.copy(), zeros.copy(), zeros.copy()
            elif k == n_steps:
                q_t, qd_t, qdd_t = q1.copy(), zeros.copy(), zeros.copy()
            else:
                q_t = q0 + float(u[idx]) * delta
                qd_t = (float(u1[idx]) / seg_dur) * delta
                qdd_t = (float(u2[idx]) / (seg_dur * seg_dur)) * delta
            pts.append(self._make_trajectory_point(t_offset + k * dt, q_t, qd_t, qdd_t, lo, hi))
        return pts

    def _sample_bspline_minjerk(
        self,
        waypoints: Sequence[np.ndarray],
        *,
        dt: float,
        v_lim: np.ndarray,
        a_lim: np.ndarray,
        j_lim: np.ndarray,
        corner_ratio: float,
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> list[TrajectoryPoint]:
        spl = _build_corner_bspline(waypoints, self._joint_scales, corner_ratio)
        spl1 = spl.derivative(1)
        spl2 = spl.derivative(2)
        spl3 = spl.derivative(3)

        # Dense dimensionless peak derivative evaluation on [0, 1].
        tau_dense = np.linspace(0.0, 1.0, 401)
        u_d, u1_d, u2_d, u3_d = _minimum_jerk_basis(tau_dense)
        p1_d = np.asarray(spl1(u_d), dtype=float)
        p2_d = np.asarray(spl2(u_d), dtype=float)
        p3_d = np.asarray(spl3(u_d), dtype=float)

        q1_d = p1_d * u1_d[:, None]
        q2_d = p2_d * (u1_d * u1_d)[:, None] + p1_d * u2_d[:, None]
        q3_d = (
            p3_d * (u1_d ** 3)[:, None]
            + 3.0 * p2_d * (u1_d * u2_d)[:, None]
            + p1_d * u3_d[:, None]
        )

        # Exact time scaling from dimensionless peak derivatives (1.02 safety margin for knot corners).
        t_v = float(np.max(np.abs(q1_d) / v_lim[None, :]))
        t_a = math.sqrt(float(np.max(np.abs(q2_d) / a_lim[None, :])))
        t_j = float(np.cbrt(float(np.max(np.abs(q3_d) / j_lim[None, :]))))
        dur = max(t_v, t_a, t_j, dt) * 1.02
        n_steps = max(2, int(math.ceil(dur / dt - 1e-12)))

        zeros = np.zeros(self.kinematics.nq, dtype=float)
        q_start = waypoints[0].copy()
        q_end = waypoints[-1].copy()

        # Verify both analytical and discrete finite-difference bounds; scale up if needed.
        for _ in range(4):
            seg_dur = n_steps * dt
            tau = np.arange(n_steps + 1, dtype=float) / n_steps
            u, u1, u2, _ = _minimum_jerk_basis(tau)
            q_arr = np.asarray(spl(u), dtype=float)
            p1 = np.asarray(spl1(u), dtype=float)
            p2 = np.asarray(spl2(u), dtype=float)

            qd_arr = (p1 * u1[:, None]) / seg_dur
            qdd_arr = (p2 * (u1 * u1)[:, None] + p1 * u2[:, None]) / (seg_dur * seg_dur)

            q_arr[0] = q_start
            q_arr[-1] = q_end
            qd_arr[0] = 0.0
            qd_arr[-1] = 0.0
            qdd_arr[0] = 0.0
            qdd_arr[-1] = 0.0
            q_arr = np.clip(q_arr, lo[None, :], hi[None, :])

            max_vr = max(
                float(np.max(np.abs(qd_arr) / v_lim[None, :])),
                float(np.max(np.abs(np.diff(q_arr, axis=0) / dt) / v_lim[None, :])),
            )
            max_ar = max(
                float(np.max(np.abs(qdd_arr) / a_lim[None, :])),
                float(np.max(np.abs(np.diff(qd_arr, axis=0) / dt) / a_lim[None, :])),
            )
            max_jr = float(np.max(np.abs(np.diff(qdd_arr, axis=0) / dt) / j_lim[None, :]))
            scale = max(1.0, max_vr, math.sqrt(max_ar), float(np.cbrt(max_jr)))
            if scale <= 1.0 + 1e-6:
                break
            n_steps = max(n_steps + 1, int(math.ceil(n_steps * scale * 1.02)))

        pts = [
            self._make_trajectory_point(
                k * dt,
                q_arr[k],
                qd_arr[k],
                qdd_arr[k],
                lo,
                hi,
            )
            for k in range(n_steps + 1)
        ]
        return pts

    def parameterize_minimum_jerk(
        self,
        waypoints: Sequence[Sequence[float] | np.ndarray | Mapping[str, float]],
        *,
        dt: float = 0.02,
        max_vel: float | Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        max_acc: float | Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        max_jerk: float | Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        collision_model: CollisionModel | None = None,
        margin: float | None = None,
    ) -> list[TrajectoryPoint]:
        """Generate a C2 minimum-jerk trajectory respecting vel, acc, jerk, and collision bounds."""
        dt_val = _check_positive_finite(dt, "dt")
        if not waypoints:
            raise ValueError("waypoints must be non-empty")

        parsed: list[np.ndarray] = [self._parse_q(waypoints[0], name="waypoints[0]")]
        for idx, wp in enumerate(waypoints[1:], start=1):
            q_wp = self._unwrap_toward(self._parse_q(wp, name=f"waypoints[{idx}]"), parsed[-1])
            if float(np.linalg.norm((q_wp - parsed[-1]) / self._joint_scales)) > 1e-9:
                parsed.append(q_wp)

        lo, hi = self._effective_limits()
        v_lim, a_lim, j_lim = self._resolve_dynamic_limits(max_vel, max_acc, max_jerk)
        zeros = np.zeros(self.kinematics.nq, dtype=float)

        if len(parsed) == 1:
            return [self._make_trajectory_point(0.0, parsed[0], zeros, zeros, lo, hi)]

        if len(parsed) == 2:
            return self._sample_single_quintic(
                parsed[0],
                parsed[1],
                dt=dt_val,
                v_lim=v_lim,
                a_lim=a_lim,
                j_lim=j_lim,
                t_offset=0.0,
                lo=lo,
                hi=hi,
                include_start=True,
            )

        # Multi-waypoint smooth C2 clamped cubic B-spline + minimum-jerk time law.
        eff_margin = (
            self.config.collision_margin_m
            if margin is None
            else _check_nonnegative_finite(margin, "margin")
        )
        cm = collision_model
        blend_ratios = (0.30, 0.18, 0.10, 0.05, 0.02) if cm is not None else (0.30,)

        for ratio in blend_ratios:
            pts = self._sample_bspline_minjerk(
                parsed,
                dt=dt_val,
                v_lim=v_lim,
                a_lim=a_lim,
                j_lim=j_lim,
                corner_ratio=ratio,
                lo=lo,
                hi=hi,
            )
            if cm is None:
                return pts
            q_samples = [pt.q for pt in pts]
            if cm.is_path_collision_free(
                q_samples,
                margin=eff_margin,
                max_step_rad=self.config.path_check_step_rad,
                max_step_m=self.config.path_check_step_m,
            ):
                return pts

        # Guaranteed collision-free C2 fallback: piecewise exact quintic segments along polyline.
        pts_all: list[TrajectoryPoint] = []
        t_accum = 0.0
        for seg_idx in range(len(parsed) - 1):
            seg_pts = self._sample_single_quintic(
                parsed[seg_idx],
                parsed[seg_idx + 1],
                dt=dt_val,
                v_lim=v_lim,
                a_lim=a_lim,
                j_lim=j_lim,
                t_offset=t_accum,
                lo=lo,
                hi=hi,
                include_start=(seg_idx == 0),
            )
            pts_all.extend(seg_pts)
            if pts_all:
                t_accum = pts_all[-1].time_s
        return pts_all

    # ------------------------------------------------------------------
    # 4. End-to-End Motion Planning
    # ------------------------------------------------------------------

    def _compute_dynamics_ratios(
        self,
        points: Sequence[TrajectoryPoint],
        dt: float,
        v_lim: np.ndarray,
        a_lim: np.ndarray,
        j_lim: np.ndarray,
    ) -> tuple[float, float, float]:
        if len(points) <= 1:
            return 0.0, 0.0, 0.0
        q_arr = np.asarray([p.q for p in points], dtype=float)
        qd_arr = np.asarray([p.qd for p in points], dtype=float)
        qdd_arr = np.asarray([p.qdd for p in points], dtype=float)
        vel_r = max(
            float(np.max(np.abs(qd_arr) / v_lim[None, :])),
            float(np.max(np.abs(np.diff(q_arr, axis=0) / dt) / v_lim[None, :])),
        )
        acc_r = max(
            float(np.max(np.abs(qdd_arr) / a_lim[None, :])),
            float(np.max(np.abs(np.diff(qd_arr, axis=0) / dt) / a_lim[None, :])),
        )
        jerk_r = float(np.max(np.abs(np.diff(qdd_arr, axis=0) / dt) / j_lim[None, :]))
        return vel_r, acc_r, jerk_r

    def plan_motion(
        self,
        q_start: Sequence[float] | np.ndarray | Mapping[str, float],
        targets_or_waypoints: Mapping[str, Any] | Sequence[Any],
        *,
        dt: float = 0.02,
        check_collision: bool = True,
        margin: float | None = None,
        max_vel: float | Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        max_acc: float | Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        max_jerk: float | Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        rng_seed: int | None = None,
        stop_at_waypoints: bool = False,
        **solver_kwargs: Any,
    ) -> MotionPlanResult:
        """End-to-end collision-free natural IK -> path detour -> C2 minimum-jerk trajectory."""
        t0 = time.perf_counter()
        dt_val = _check_positive_finite(dt, "dt")
        qs = self._parse_q(q_start, name="q_start")
        use_collision = bool(check_collision and self.collision_model is not None)
        eff_margin = (
            self.config.collision_margin_m
            if margin is None
            else _check_nonnegative_finite(margin, "margin")
        )
        cm = self.collision_model if use_collision else None
        v_lim, a_lim, j_lim = self._resolve_dynamic_limits(max_vel, max_acc, max_jerk)

        # Normalize targets_or_waypoints into legs of joint goals.
        ik_results: list[NaturalIKResult] = []
        goal_knots: list[np.ndarray] = [qs.copy()]

        if isinstance(targets_or_waypoints, Mapping):
            target_seq: list[Mapping[str, Any]] | None = [targets_or_waypoints]
            joint_seq: list[np.ndarray] | None = None
        elif isinstance(targets_or_waypoints, Sequence) and not isinstance(targets_or_waypoints, (str, bytes)):
            if len(targets_or_waypoints) == 0:
                raise ValueError("targets_or_waypoints must be non-empty")
            first = targets_or_waypoints[0]
            if isinstance(first, Mapping):
                # Distinguish Cartesian EE target dicts from joint-name -> angle dicts.
                ee_set = set(self.kinematics.ee_frame_ids.keys())
                if any(k in ee_set for k in first.keys()):
                    target_seq = list(targets_or_waypoints)
                    joint_seq = None
                else:
                    target_seq = None
                    joint_seq = [self._parse_q(w, name=f"waypoint[{i}]") for i, w in enumerate(targets_or_waypoints)]
            else:
                target_seq = None
                joint_seq = [self._parse_q(w, name=f"waypoint[{i}]") for i, w in enumerate(targets_or_waypoints)]
        else:
            raise ValueError("targets_or_waypoints must be a target mapping or a non-empty sequence")

        if target_seq is not None:
            q_curr = qs.copy()
            for idx, tgt in enumerate(target_seq):
                ik_res = self.solve_natural_ik(
                    tgt,
                    q_init=q_curr,
                    check_collision=use_collision,
                    margin=eff_margin,
                    **solver_kwargs,
                )
                ik_results.append(ik_res)
                if not ik_res.success:
                    return MotionPlanResult(
                        success=False,
                        points=(),
                        waypoints=(qs.copy(),),
                        q_start=qs.copy(),
                        q_goal=q_curr.copy(),
                        duration_s=0.0,
                        dt=dt_val,
                        detour_used=False,
                        min_clearance_m=ik_res.min_clearance_m,
                        in_collision=ik_res.in_collision,
                        max_vel_ratio=0.0,
                        max_acc_ratio=0.0,
                        max_jerk_ratio=0.0,
                        solve_time_s=time.perf_counter() - t0,
                        message=f"waypoint {idx} natural IK failed: {ik_res.message}",
                        ik_results=tuple(ik_results),
                    )
                q_next = self._unwrap_toward(ik_res.q, q_curr)
                goal_knots.append(q_next)
                q_curr = q_next
        else:
            assert joint_seq is not None
            q_curr = qs.copy()
            for idx, q_wp in enumerate(joint_seq):
                q_u = self._unwrap_toward(q_wp, q_curr)
                if idx == 0 and float(np.linalg.norm((q_u - qs) / self._joint_scales)) <= 1e-8:
                    continue
                goal_knots.append(q_u)
                q_curr = q_u

        # Plan collision-free path and C2 minimum-jerk trajectory for each leg.
        all_waypoints: list[np.ndarray] = [goal_knots[0].copy()]
        all_points: list[TrajectoryPoint] = []
        detour_used = False
        base_seed = self.config.rng_seed if rng_seed is None else int(rng_seed)
        lo, hi = self._effective_limits()

        if len(goal_knots) == 1:
            zeros = np.zeros(self.kinematics.nq, dtype=float)
            pt0 = self._make_trajectory_point(0.0, qs, zeros, zeros, lo, hi)
            rep0 = cm.check(qs, margin=eff_margin) if cm is not None else None
            return MotionPlanResult(
                success=not (rep0 is not None and rep0.in_collision),
                points=(pt0,),
                waypoints=(qs.copy(),),
                q_start=qs.copy(),
                q_goal=qs.copy(),
                duration_s=0.0,
                dt=dt_val,
                detour_used=False,
                min_clearance_m=float(rep0.min_clearance_m) if rep0 is not None else math.inf,
                in_collision=bool(rep0.in_collision) if rep0 is not None else False,
                max_vel_ratio=0.0,
                max_acc_ratio=0.0,
                max_jerk_ratio=0.0,
                solve_time_s=time.perf_counter() - t0,
                message="already at goal" if not (rep0 and rep0.in_collision) else "start state in collision",
                ik_results=tuple(ik_results),
            )

        leg_paths: list[list[np.ndarray]] = []
        for leg_idx in range(len(goal_knots) - 1):
            leg_start = goal_knots[leg_idx]
            leg_goal = goal_knots[leg_idx + 1]
            leg_path = self.plan_collision_free_path(
                leg_start,
                leg_goal,
                check_collision=use_collision,
                margin=eff_margin,
                rng_seed=base_seed + leg_idx * 97,
            )
            if not leg_path:
                rep_s = cm.check(leg_start, margin=eff_margin) if cm is not None else None
                rep_g = cm.check(leg_goal, margin=eff_margin) if cm is not None else None
                min_c = min(
                    float(rep_s.min_clearance_m) if rep_s is not None else math.inf,
                    float(rep_g.min_clearance_m) if rep_g is not None else math.inf,
                )
                return MotionPlanResult(
                    success=False,
                    points=(),
                    waypoints=tuple(all_waypoints),
                    q_start=qs.copy(),
                    q_goal=goal_knots[-1].copy(),
                    duration_s=0.0,
                    dt=dt_val,
                    detour_used=detour_used,
                    min_clearance_m=min_c,
                    in_collision=True,
                    max_vel_ratio=0.0,
                    max_acc_ratio=0.0,
                    max_jerk_ratio=0.0,
                    solve_time_s=time.perf_counter() - t0,
                    message=f"collision-free path planning failed on leg {leg_idx}",
                    ik_results=tuple(ik_results),
                )

            if len(leg_path) > 2:
                detour_used = True
            leg_paths.append(leg_path)
            all_waypoints.extend(w.copy() for w in leg_path[1:])

        if stop_at_waypoints or len(leg_paths) == 1:
            t_offset = 0.0
            for leg_idx, leg_path in enumerate(leg_paths):
                leg_pts = self.parameterize_minimum_jerk(
                    leg_path,
                    dt=dt_val,
                    max_vel=v_lim,
                    max_acc=a_lim,
                    max_jerk=j_lim,
                    collision_model=cm,
                    margin=eff_margin,
                )
                if leg_idx == 0:
                    all_points.extend(leg_pts)
                else:
                    for pt in leg_pts[1:]:
                        all_points.append(
                            TrajectoryPoint(
                                time_s=float(t_offset + pt.time_s),
                                q=pt.q,
                                qd=pt.qd,
                                qdd=pt.qdd,
                                joint_positions=pt.joint_positions,
                                joint_velocities=pt.joint_velocities,
                                joint_accelerations=pt.joint_accelerations,
                                driver_positions=pt.driver_positions,
                                driver_velocities=pt.driver_velocities,
                                driver_accelerations=pt.driver_accelerations,
                                driver_by_name=pt.driver_by_name,
                                driver_by_motor_id=pt.driver_by_motor_id,
                                driver_groups=pt.driver_groups,
                            )
                        )
                if all_points:
                    t_offset = all_points[-1].time_s
        else:
            # Blend continuously across intermediate waypoints with a single C2 minimum-jerk curve.
            all_points.extend(
                self.parameterize_minimum_jerk(
                    all_waypoints,
                    dt=dt_val,
                    max_vel=v_lim,
                    max_acc=a_lim,
                    max_jerk=j_lim,
                    collision_model=cm,
                    margin=eff_margin,
                )
            )

        # Final dense collision verification and dynamics ratio report.
        min_clearance_m = math.inf
        in_collision = False
        if cm is not None and all_points:
            path_rep = cm.check_path(
                [pt.q for pt in all_points],
                margin=eff_margin,
                max_step_rad=self.config.path_check_step_rad,
                max_step_m=self.config.path_check_step_m,
            )
            min_clearance_m = float(path_rep.min_clearance_m)
            in_collision = bool(path_rep.in_collision)

        vel_r, acc_r, jerk_r = self._compute_dynamics_ratios(all_points, dt_val, v_lim, a_lim, j_lim)
        duration_s = float(all_points[-1].time_s) if all_points else 0.0
        ok = bool(all_points) and (not in_collision)
        msg = (
            f"planned {len(all_points)} pts ({duration_s:.3f}s, detour={'yes' if detour_used else 'no'})"
            if ok
            else f"trajectory collision check failed (min_clearance={min_clearance_m * 1000.0:.2f}mm)"
        )
        return MotionPlanResult(
            success=ok,
            points=tuple(all_points),
            waypoints=tuple(all_waypoints),
            q_start=qs.copy(),
            q_goal=all_points[-1].q.copy() if all_points else goal_knots[-1].copy(),
            duration_s=duration_s,
            dt=dt_val,
            detour_used=detour_used,
            min_clearance_m=min_clearance_m,
            in_collision=in_collision,
            max_vel_ratio=vel_r,
            max_acc_ratio=acc_r,
            max_jerk_ratio=jerk_r,
            solve_time_s=time.perf_counter() - t0,
            message=msg,
            ik_results=tuple(ik_results),
        )


__all__ = [
    "MotionPlanResult",
    "NaturalIKResult",
    "NaturalMotionConfig",
    "NaturalMotionPlanner",
]
