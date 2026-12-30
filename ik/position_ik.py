"""General-purpose multi-chain position IK with fast analytic LM and optional CasADi backend."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
from itertools import islice, product
import logging
import math
from numbers import Real
import os
from pathlib import Path
import subprocess
import time
from types import EllipsisType
from typing import Any

import numpy as np
import pinocchio as pin
from scipy.linalg.lapack import dposv

from .config import PositionIKConfig, RobotConfig, resolve_task_weights
from .kinematics import RobotKinematics, base_yaw_residual_and_jac
from .types import IKCandidate, IKResult, Pose


logger = logging.getLogger(__name__)

_GroupCandidate = tuple[np.ndarray, dict[str, float], dict[str, float], float]


@dataclass(frozen=True)
class _TaskSpec:
    mode_kind: str
    pos_weights: np.ndarray
    ori_weights: np.ndarray
    pos_sqrt: np.ndarray
    ori_sqrt: np.ndarray
    pos_idx: np.ndarray
    ori_idx: np.ndarray
    all_pos: bool
    all_ori: bool
    uniform_pos: bool
    uniform_ori: bool
    pos_active: bool
    ori_active: bool
    raw_pos_zero: bool
    raw_ori_zero: bool
    is_default_6d: bool


def _spd_solve(h_mat: np.ndarray, rhs: np.ndarray) -> np.ndarray | None:
    """Fast Cholesky solve for small SPD normal matrices via LAPACK dposv."""
    _, sol, info = dposv(h_mat, rhs, lower=0, overwrite_a=0, overwrite_b=0)
    if info == 0:
        return sol
    try:
        return np.linalg.solve(h_mat, rhs)
    except np.linalg.LinAlgError:
        return None


def _axis_free_residual_and_jac(
    cur_rot: np.ndarray,
    target_rot: np.ndarray,
    jac_ang_base: np.ndarray | None,
) -> tuple[np.ndarray, float, np.ndarray | None]:
    """Exact 2D geodesic tool-Z axis alignment error and analytical Jacobian (-de/dq).

    Aligns cur_rot[:, 2] to target_rot[:, 2] with complete invariance to tool-Z spin.
    """
    z_cur = cur_rot[:, 2]
    v0 = float(target_rot[0, 0] * z_cur[0] + target_rot[1, 0] * z_cur[1] + target_rot[2, 0] * z_cur[2])
    v1 = float(target_rot[0, 1] * z_cur[0] + target_rot[1, 1] * z_cur[1] + target_rot[2, 1] * z_cur[2])
    v2 = float(target_rot[0, 2] * z_cur[0] + target_rot[1, 2] * z_cur[1] + target_rot[2, 2] * z_cur[2])
    s = math.hypot(v0, v1)
    phi = math.atan2(s, v2)
    if s > 1e-12:
        g = phi / s
        e_2d = np.array([g * v1, -g * v0], dtype=float)
    elif v2 >= 0.0:
        g = 1.0
        e_2d = np.zeros(2, dtype=float)
    else:
        e_2d = np.array([math.pi, 0.0], dtype=float)

    if jac_ang_base is None:
        return e_2d, phi, None

    if s <= 1e-6 and v2 < 0.0:
        return e_2d, phi, target_rot[:, :2].T @ jac_ang_base

    c = (s * v2 - phi) / (s * s * s) if s > 1e-6 else (-2.0 / 3.0)
    k = 1.0 + c * v2
    m01 = -v0 * v1 * k
    m_mat = np.array(
        [
            [g * v2 + v1 * v1 * k, m01, -g * v0],
            [m01, g * v2 + v0 * v0 * k, -g * v1],
        ],
        dtype=float,
    )
    return e_2d, phi, (m_mat @ target_rot.T) @ jac_ang_base


def _expired(deadline: float | None) -> bool:
    return deadline is not None and time.perf_counter() >= deadline


def _convergence_message(timed_out: bool) -> str:
    return "converged (timeout before optional refinement)" if timed_out else "converged"


def _resolve_trust_region_step(step: float | str | None, step_cap: float | None) -> float:
    if step == "auto":
        return 0.12 if step_cap is not None else 0.5
    return math.inf if step is None else float(step)


def _candidate_indices(sizes: Sequence[int], *, combinations: bool) -> Iterator[tuple[int, ...]]:
    """Keep primary and single-group variations first, then try simultaneous changes."""
    primary = (0,) * len(sizes)
    yield primary
    for i, size in enumerate(sizes):
        for j in range(1, size):
            yield primary[:i] + (j,) + primary[i + 1:]
    if combinations and len(sizes) > 1:
        for indices in product(*(range(size) for size in sizes)):
            if sum(i != 0 for i in indices) > 1:
                yield indices


class GeneralPositionIK:
    """General position inverse kinematics solver for arbitrary fixed-base URDF robots.

    Highlights:
    - Works with any single-arm, dual-arm, or waist-coupled robot via RobotConfig.
    - Default ``lm`` backend uses Pinocchio analytical geometric Jacobians with
      active-set bound projection and nullspace posture/smoothness regularization,
      typically converging in ~0.5-3 ms in pure Python without external NLP overhead.
    - Independent kinematic chains (e.g. fixed-base left & right arms) are solved
      separately so one arm's singularity or unreachability cannot degrade the other.
    - Optional ``casadi`` backend uses smooth singularity-free Frobenius orientation
      cost, normalized quaternion inputs, config-hashed ``.so`` caching, and safe
      ``subprocess`` compilation.
    """

    def __init__(
        self,
        robot_config: RobotConfig,
        ik_config: PositionIKConfig | None = None,
        *,
        kinematics: RobotKinematics | None = None,
    ) -> None:
        self.robot_config = robot_config
        self.ik_config = ik_config or PositionIKConfig()
        self.kinematics = kinematics or RobotKinematics(robot_config)
        self.init_time_s = 0.0
        self.last_result: IKResult | None = None
        self._casadi_solvers: dict[tuple[str, ...], Any] = {}
        self._group_index_cache: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]] = {}
        self._ee_configs = {ee.name: ee for ee in robot_config.end_effectors}
        self._default_task_specs: dict[str, _TaskSpec] = self._resolve_task_specs(
            tuple(self._ee_configs.keys()), None, None
        )

        if self.ik_config.backend == "casadi":
            start = time.perf_counter()
            self._init_casadi_backends()
            self.init_time_s = time.perf_counter() - start

    def _build_task_spec(
        self,
        mode: str,
        raw_weights: Sequence[float] | None,
    ) -> _TaskSpec:
        cfg = self.ik_config
        mode_kind, w6 = resolve_task_weights(mode, raw_weights)
        w_pos_raw = np.asarray(w6[:3], dtype=float)
        if mode_kind == "axis_free":
            w_ori_raw = np.asarray(w6[3:5], dtype=float)
        elif mode_kind == "position_yaw":
            w_ori_raw = np.asarray([w6[5]], dtype=float)
        else:
            w_ori_raw = np.asarray(w6[3:], dtype=float)
        pos_w = cfg.pos_weight * w_pos_raw
        ori_w = cfg.ori_weight * w_ori_raw
        pos_idx = np.flatnonzero(pos_w > 0.0)
        ori_idx = np.flatnonzero(ori_w > 0.0)
        if pos_idx.size == 0 and ori_idx.size == 0:
            raise ValueError("effective task weights have no active axis")
        all_pos = pos_idx.size == 3
        all_ori = mode_kind == "cartesian" and ori_idx.size == 3
        uniform_pos = all_pos and bool(pos_w[0] == pos_w[1] == pos_w[2])
        uniform_ori = all_ori and bool(ori_w[0] == ori_w[1] == ori_w[2])
        is_legacy_pose = mode == "pose" and raw_weights is None
        return _TaskSpec(
            mode_kind=mode_kind,
            pos_weights=pos_w,
            ori_weights=ori_w,
            pos_sqrt=np.sqrt(pos_w[pos_idx]) if pos_idx.size else np.empty(0, dtype=float),
            ori_sqrt=np.sqrt(ori_w[ori_idx]) if ori_idx.size else np.empty(0, dtype=float),
            pos_idx=pos_idx,
            ori_idx=ori_idx,
            all_pos=all_pos,
            all_ori=all_ori,
            uniform_pos=uniform_pos,
            uniform_ori=uniform_ori,
            pos_active=pos_idx.size > 0,
            ori_active=ori_idx.size > 0,
            raw_pos_zero=is_legacy_pose and cfg.pos_weight == 0.0,
            raw_ori_zero=is_legacy_pose and cfg.ori_weight == 0.0,
            is_default_6d=is_legacy_pose,
        )

    def _resolve_task_specs(
        self,
        ee_names: Sequence[str],
        task_mode: str | Mapping[str, str] | None,
        task_weights: Sequence[float] | Mapping[str, Sequence[float]] | None,
    ) -> dict[str, _TaskSpec]:
        if task_mode is None and task_weights is None and hasattr(self, "_default_task_specs"):
            return self._default_task_specs
        cfg = self.ik_config
        specs: dict[str, _TaskSpec] = {}
        mode_is_map = isinstance(task_mode, Mapping)
        weights_is_map = isinstance(task_weights, Mapping)
        if mode_is_map:
            unknown = [k for k in task_mode if k not in self._ee_configs]
            if unknown:
                raise ValueError(f"unknown end-effector in task_mode: {unknown}")
        if weights_is_map:
            unknown = [k for k in task_weights if k not in self._ee_configs]
            if unknown:
                raise ValueError(f"unknown end-effector in task_weights: {unknown}")

        for name in ee_names:
            ee = self._ee_configs[name]
            call_mode = task_mode.get(name) if mode_is_map else task_mode
            call_weights = task_weights.get(name) if weights_is_map else task_weights

            if call_mode is not None or call_weights is not None:
                eff_mode = call_mode if call_mode is not None else (cfg.task_mode or ee.task_mode)
                eff_weights = call_weights
            elif cfg.task_mode is not None or cfg.task_weights is not None:
                eff_mode = cfg.task_mode if cfg.task_mode is not None else ee.task_mode
                eff_weights = cfg.task_weights
            else:
                eff_mode = ee.task_mode
                eff_weights = ee.task_weights

            specs[name] = self._build_task_spec(eff_mode, eff_weights)
        return specs

    def _group_joint_scales(self, q_indices: np.ndarray) -> np.ndarray | None:
        kin = self.kinematics
        if not kin.is_mixed_chain or q_indices.size == 0:
            return None
        pris = kin.prismatic_mask[q_indices]
        rev = kin.revolute_mask[q_indices]
        if np.any(pris) and np.any(rev):
            return np.where(pris, self.ik_config.prismatic_scale_m, 1.0)
        return None

    @property
    def nq(self) -> int:
        return self.kinematics.nq

    @property
    def active_joint_names(self) -> tuple[str, ...]:
        return self.kinematics.active_joint_names

    @property
    def end_effector_names(self) -> tuple[str, ...]:
        return tuple(self.kinematics.ee_frame_ids.keys())

    def forward_kinematics(
        self,
        q: Sequence[float] | np.ndarray,
        ee_names: Sequence[str] | None = None,
    ) -> dict[str, Pose]:
        return self.kinematics.forward_kinematics(q, ee_names=ee_names)

    def solve_calibrated(
        self,
        targets: Mapping[str, Any],
        calibration: Any,
        *,
        q_init: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        **kwargs: Any,
    ) -> IKResult:
        """Solve position IK for physical targets using a verified CalibrationProfile.

        ``q_init`` is interpreted as raw encoder measurements, and the returned
        ``IKResult.q`` / ``joint_positions`` are motor commands compensated for
        both joint zero-offsets and 6D rigid tool mount offsets.
        """
        if calibration.config_fingerprint != self.kinematics.config_fingerprint():
            raise ValueError("CalibrationProfile config_fingerprint does not match this RobotKinematics")
        target_poses = self._normalize_targets(targets)
        comp_targets = calibration.compensate_targets(target_poses)
        if q_init is None:
            q_init_actual = None
        else:
            q_meas = (
                self.kinematics.q_from_dict(q_init)
                if isinstance(q_init, Mapping)
                else np.asarray(q_init, dtype=float)
            )
            q_init_actual = calibration.measured_to_actual_q(q_meas, self.kinematics)
        offsets = calibration.joint_offset_vector(self.kinematics)
        # Shift solver bounds into physical joint space so q_cmd = q_actual - b
        # strictly respects URDF command limits [lower, upper].
        kin = self.kinematics
        eff_low = kin.lower_limits + offsets
        eff_high = kin.upper_limits + offsets
        if np.any(kin.continuous_mask):
            eff_low[kin.continuous_mask] = kin.lower_limits[kin.continuous_mask]
            eff_high[kin.continuous_mask] = kin.upper_limits[kin.continuous_mask]
        if "lower_limits_override" not in kwargs and "upper_limits_override" not in kwargs:
            kwargs = {**kwargs, "lower_limits_override": eff_low, "upper_limits_override": eff_high}
        raw = self.solve(comp_targets, q_init=q_init_actual, **kwargs)
        q_cmd = calibration.actual_to_command_q(raw.q, self.kinematics)
        active_idx = self._group_joint_indices(tuple(target_poses.keys()))[0]
        cmd_low = kin.lower_limits.copy()
        cmd_high = kin.upper_limits.copy()
        cmd_low[kin.continuous_mask], cmd_high[kin.continuous_mask] = -math.inf, math.inf

        def _cmd_margin(q_c: np.ndarray) -> float:
            return self._limit_margin(q_c, active_idx, cmd_low, cmd_high)

        candidates = []
        for c in raw.candidates:
            c_cmd = calibration.actual_to_command_q(c.q, self.kinematics)
            candidates.append(
                IKCandidate(
                    q=c_cmd,
                    joint_positions=self.kinematics.q_to_dict(c_cmd),
                    position_errors=dict(c.position_errors),
                    orientation_errors=dict(c.orientation_errors),
                    min_limit_margin=_cmd_margin(c_cmd),
                    max_joint_delta=c.max_joint_delta,
                )
            )
        result = IKResult(
            success=raw.success,
            q=q_cmd,
            joint_positions=self.kinematics.q_to_dict(q_cmd),
            position_errors=dict(raw.position_errors),
            orientation_errors=dict(raw.orientation_errors),
            iterations=raw.iterations,
            solve_time_s=raw.solve_time_s,
            message=raw.message,
            min_limit_margin=_cmd_margin(q_cmd),
            candidates=tuple(candidates),
        )
        self.last_result = result
        return result

    def get_ee_q(self, q: Sequence[float] | np.ndarray, ee_name: str) -> np.ndarray:
        return self.kinematics.get_ee_q(q, ee_name)

    def _wrapped_mask(
        self,
        phys_low: np.ndarray | None = None,
        phys_high: np.ndarray | None = None,
    ) -> np.ndarray:
        kin = self.kinematics
        lo = kin.lower_limits if phys_low is None else phys_low
        hi = kin.upper_limits if phys_high is None else phys_high
        mask = kin.continuous_mask.copy()
        if self.ik_config.wrap_full_turn_joints:
            mask |= kin.revolute_mask & (hi - lo >= math.tau - 1e-6)
        return mask

    def _wrap_angles_for_limits(
        self,
        q: np.ndarray,
        mask: np.ndarray,
        q_anchor: np.ndarray,
        step_cap: float | None,
        *,
        phys_low: np.ndarray | None = None,
        phys_high: np.ndarray | None = None,
    ) -> np.ndarray:
        """Choose equivalent output angles without introducing a jump in a capped solve."""
        if step_cap is not None or not mask.any():
            return q
        kin = self.kinematics
        lo_all = kin.lower_limits if phys_low is None else phys_low
        hi_all = kin.upper_limits if phys_high is None else phys_high
        q = np.array(q, dtype=float, copy=True)
        for j in np.flatnonzero(mask):
            if kin.continuous_mask[j]:
                q[j] = (q[j] + math.pi) % math.tau - math.pi
                continue
            lo, hi = lo_all[j], hi_all[j]
            # The equivalent nearest the projected anchor is at most one turn
            # outside the interval. Only a sub-microradian seam gap needs clipping.
            anchor = min(hi, max(lo, q_anchor[j]))
            val = anchor + math.remainder(q[j] - anchor, math.tau)
            if val < lo and val + math.tau <= hi:
                val += math.tau
            elif val > hi and val - math.tau >= lo:
                val -= math.tau
            q[j] = min(hi, max(lo, val))
        return q

    def _prepare_q_init(
        self,
        q_init: Sequence[float] | np.ndarray | Mapping[str, float] | None,
        low: np.ndarray,
        high: np.ndarray,
    ) -> np.ndarray:
        if q_init is None:
            return self.kinematics.nominal_q.copy()
        if isinstance(q_init, Mapping):
            arr = self.kinematics.q_from_dict(q_init, require_all=False)
            if np.any(arr < low - 1e-2) or np.any(arr > high + 1e-2):
                raise ValueError("joint position outside URDF limits beyond limit_tolerance")
        else:
            arr = np.asarray(q_init, dtype=float).reshape(-1)
            if arr.shape != (self.nq,) or not np.isfinite(arr).all():
                raise ValueError(f"q_init must be a finite vector of length {self.nq}")
        return np.clip(arr, low, high)

    def _normalize_targets(self, targets: Mapping[str, Any]) -> dict[str, Pose]:
        if not isinstance(targets, Mapping) or not targets:
            raise ValueError("targets must be a non-empty mapping of end-effector name -> Pose")
        normalized: dict[str, Pose] = {}
        for name, raw_pose in targets.items():
            if name not in self.kinematics.ee_frame_ids:
                raise ValueError(
                    f"unknown end-effector '{name}'; available: {self.end_effector_names}"
                )
            normalized[name] = Pose.from_any(raw_pose)
        return normalized

    def solve(
        self,
        targets: Mapping[str, Any],
        *,
        q_init: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        max_iterations: int | None = None,
        pos_tolerance: float | None = None,
        ori_tolerance: float | None = None,
        max_step_rad: float | None = None,
        max_step_m: float | None = None,
        max_restarts: int | None = None,
        diversity: bool = False,
        max_candidates: int = 8,
        validator: Callable[[np.ndarray], bool] | None = None,
        timeout_s: float | None = None,
        rng_seed: int | None = 42,
        task_mode: str | Mapping[str, str] | None = None,
        task_weights: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
        lower_limits_override: np.ndarray | None = None,
        upper_limits_override: np.ndarray | None = None,
    ) -> IKResult:
        """Solve position IK for one or more configured end-effectors.

        When ``diversity=True`` (or when ``validator`` rejects the fast primary solution),
        redundant chains automatically sample multiple multi-start + SVD nullspace
        branches so callers (e.g. MoveIt / FCL collision checkers) can pick a valid
        collision-free posture without falling back to slower solvers.

        With ``max_step_rad`` / ``max_step_m``, all attempts stay within the initial
        joint box. On a miss, LM can pull toward the initial posture and polish even
        when ``max_restarts=0``. Set ``proximal_fallback=False`` to skip these stages.

        ``task_mode`` and ``task_weights`` allow per-EE 3D/4D/5D/6D task masking
        (``"pose"``, ``"position_only"``, ``"axis_free"``, ``"orientation_only"``,
        ``"position_yaw"``, or custom 6-vector weights).

        ``timeout_s`` is a cooperative budget across groups, restarts and validation.
        A complete, valid solution survives a timeout during optional refinement.
        An in-flight validator or native solver call cannot be interrupted.
        Set ``rng_seed=None`` for fresh random restart seeds.

        Never silently swallows invalid inputs (raises ValueError); returns an
        ``IKResult`` with ``success=False`` if tolerances or ``validator`` are not met.
        """
        t0 = time.perf_counter()
        if timeout_s is not None and (
            isinstance(timeout_s, bool) or not isinstance(timeout_s, Real)
            or not math.isfinite(timeout_s) or timeout_s <= 0.0
        ):
            raise ValueError("timeout_s must be positive and finite")
        if max_step_rad is not None and (
            isinstance(max_step_rad, bool) or not isinstance(max_step_rad, Real)
            or not math.isfinite(max_step_rad) or max_step_rad <= 0.0
        ):
            raise ValueError("max_step_rad must be positive and finite")
        if max_step_m is not None and (
            isinstance(max_step_m, bool) or not isinstance(max_step_m, Real)
            or not math.isfinite(max_step_m) or max_step_m <= 0.0
        ):
            raise ValueError("max_step_m must be positive and finite")
        deadline = None if timeout_s is None else t0 + float(timeout_s)
        target_poses = self._normalize_targets(targets)
        task_specs = self._resolve_task_specs(tuple(target_poses.keys()), task_mode, task_weights)
        # Preserve unwrapped inputs from previous capped solves. Only physical
        # limits contribute to reported margins, independently of the step box.
        kin = self.kinematics
        phys_low = (
            kin.lower_limits.copy()
            if lower_limits_override is None
            else np.asarray(lower_limits_override, dtype=float).reshape(-1).copy()
        )
        phys_high = (
            kin.upper_limits.copy()
            if upper_limits_override is None
            else np.asarray(upper_limits_override, dtype=float).reshape(-1).copy()
        )
        if phys_low.shape != (self.nq,) or phys_high.shape != (self.nq,) or np.any(phys_low > phys_high):
            raise ValueError("invalid lower_limits_override / upper_limits_override")
        wrapped = self._wrapped_mask(phys_low, phys_high)
        limit_low = phys_low.copy()
        limit_high = phys_high.copy()
        limit_low[wrapped], limit_high[wrapped] = -math.inf, math.inf
        q_start = self._prepare_q_init(q_init, limit_low, limit_high)

        cfg = self.ik_config
        max_iter = cfg.max_iterations if max_iterations is None else int(max_iterations)
        pos_tol = cfg.pos_tolerance if pos_tolerance is None else float(pos_tolerance)
        ori_tol = cfg.ori_tolerance if ori_tolerance is None else float(ori_tolerance)
        step_cap_rad = cfg.max_step_rad if max_step_rad is None else float(max_step_rad)
        step_cap_m = cfg.max_step_m if max_step_m is None else float(max_step_m)
        restarts = cfg.max_restarts if max_restarts is None else int(max_restarts)
        max_cands = max(1, min(16, int(max_candidates)))

        has_step_cap = step_cap_rad is not None or step_cap_m is not None
        low, high = limit_low, limit_high
        step_cap: float | None = None
        if has_step_cap:
            cap_vec = np.full(self.nq, math.inf, dtype=float)
            if step_cap_rad is not None:
                cap_vec[~kin.prismatic_mask] = step_cap_rad
            if step_cap_m is not None:
                cap_vec[kin.prismatic_mask] = step_cap_m
            elif step_cap_rad is not None:
                cap_vec[kin.prismatic_mask] = (
                    step_cap_rad * cfg.prismatic_scale_m if kin.is_mixed_chain else step_cap_rad
                )
            finite_cap = np.isfinite(cap_vec)
            low = np.maximum(low, q_start - cap_vec)
            high = np.minimum(high, q_start + cap_vec)
            # Round only outward errors inward. nextafter cannot cross q_start.
            np.nextafter(low, q_start, out=low, where=finite_cap & (q_start - low > cap_vec))
            np.nextafter(high, q_start, out=high, where=finite_cap & (high - q_start > cap_vec))
            step_cap = (
                step_cap_rad
                if step_cap_rad is not None
                else (step_cap_m / cfg.prismatic_scale_m if kin.is_mixed_chain else step_cap_m)
            )

        wrap_cap_flag = step_cap_rad

        def _make_candidate(
            q_vec: np.ndarray,
            pe: Mapping[str, float],
            oe: Mapping[str, float],
            active_idx: np.ndarray,
        ) -> IKCandidate:
            margin = self._limit_margin(q_vec, active_idx, limit_low, limit_high)
            return IKCandidate(
                q=q_vec.copy(),
                joint_positions=kin.q_to_dict(q_vec),
                position_errors=dict(pe),
                orientation_errors=dict(oe),
                min_limit_margin=margin,
                max_joint_delta=float(np.max(np.abs(q_vec - q_start))) if q_vec.size else 0.0,
            )

        active_groups: list[tuple[tuple[str, ...], dict[str, Pose], np.ndarray]] = []
        for group in kin.ee_groups:
            group_targets = {name: target_poses[name] for name in group if name in target_poses}
            if group_targets:
                q_idx, _ = self._group_joint_indices(tuple(group_targets))
                active_groups.append((group, group_targets, q_idx))
        active_arr = (
            active_groups[0][2]
            if len(active_groups) == 1
            else np.concatenate([idx for _, _, idx in active_groups])
        )

        q_sol = self._wrap_angles_for_limits(
            q_start.copy(), wrapped, q_start, wrap_cap_flag, phys_low=phys_low, phys_high=phys_high
        )
        total_iters = 0
        pos_errors: dict[str, float] = {}
        ori_errors: dict[str, float] = {}
        messages: list[str] = []
        final_candidates: list[IKCandidate] = []

        # Validate complete configurations only. A partial solution may be invalid
        # until a later group moves, or become invalid after that move.
        passes = (False, True) if validator is not None and not diversity else (diversity,)
        for sample in passes:
            group_candidates: list[list[_GroupCandidate]] = []
            for group, group_targets, q_idx in active_groups:
                if _expired(deadline):
                    break
                all_default_6d = all(task_specs[name].is_default_6d for name in group_targets)
                # Partial coupled groups or custom task masks use LM.
                if (
                    cfg.backend == "casadi"
                    and not sample
                    and len(group_targets) == len(group)
                    and all_default_6d
                ):
                    # Keep the finite scalar model limits for the native solver.
                    lb = phys_low if not has_step_cap else low
                    ub = phys_high if not has_step_cap else high
                    g_q, g_iters, g_ok, g_pos, g_ori, g_msg = self._solve_group_casadi(
                        group, group_targets, q_sol, lb, ub, pos_tol, ori_tol
                    )
                    g_q = self._wrap_angles_for_limits(
                        g_q, wrapped, q_start, wrap_cap_flag, phys_low=phys_low, phys_high=phys_high
                    )
                    margin = self._limit_margin(g_q, q_idx, low, high)
                    g_cands = [(g_q, g_pos, g_ori, margin)] if g_ok else []
                else:
                    g_q, g_iters, g_ok, g_pos, g_ori, g_msg, g_cands = self._solve_group_lm(
                        group_targets, q_sol, q_start, low, high,
                        max_iter=max_iter, pos_tol=pos_tol, ori_tol=ori_tol,
                        max_restarts=restarts, diversity=sample, step_cap=step_cap,
                        wrap_cap=wrap_cap_flag,
                        max_candidates=max(8, max_cands) if validator is not None else max_cands,
                        deadline=deadline, rng_seed=rng_seed,
                        task_specs=task_specs,
                        phys_low=phys_low,
                        phys_high=phys_high,
                    )
                q_sol = g_q
                total_iters += g_iters
                pos_errors.update(g_pos)
                ori_errors.update(g_ori)
                if not g_ok:
                    messages.append(f"{'+'.join(group_targets)}: {g_msg}")
                group_candidates.append(g_cands)

            if messages or len(group_candidates) != len(active_groups):
                break

            # Cover the entire two-group grid (at most 16 x 16), with the same
            # fixed budget for larger systems instead of exponential search.
            sizes = [len(cands) for cands in group_candidates]
            choices = _candidate_indices(sizes, combinations=validator is not None)
            for indices in islice(choices, 256):
                # At expiry only the already merged primary can be returned, and
                # only if no validator still needs to approve it.
                if _expired(deadline) and (validator is not None or any(indices)):
                    break
                q_test = q_sol
                pe, oe = pos_errors, ori_errors
                if any(indices):
                    q_test = q_sol.copy()
                    pe, oe = pos_errors.copy(), ori_errors.copy()
                    for (_, _, idx), cands, i in zip(active_groups, group_candidates, indices):
                        if i:
                            cq, cpe, coe, _ = cands[i]
                            q_test[idx] = cq[idx]
                            pe.update(cpe)
                            oe.update(coe)
                if validator is not None:
                    if not validator(q_test.copy()):
                        continue
                    if _expired(deadline):
                        break
                final_candidates.append(_make_candidate(q_test, pe, oe, active_arr))
                if len(final_candidates) >= max_cands or (validator is not None and not diversity):
                    break
            if final_candidates:
                break

        all_converged = bool(final_candidates)
        if all_converged:
            primary = final_candidates[0]
            q_sol = primary.q.copy()
            joint_positions = dict(primary.joint_positions)
            pos_errors, ori_errors = primary.position_errors.copy(), primary.orientation_errors.copy()
        else:
            joint_positions = kin.q_to_dict(q_sol)
            if _expired(deadline):
                messages = ["IK timeout"]
            elif not messages:
                messages.append("all converged candidates rejected by validator")

        min_margin = (
            final_candidates[0].min_limit_margin
            if final_candidates
            else self._limit_margin(q_sol, active_arr, limit_low, limit_high)
        )
        elapsed = time.perf_counter() - t0
        result = IKResult(
            success=all_converged,
            q=q_sol,
            joint_positions=joint_positions,
            position_errors=pos_errors,
            orientation_errors=ori_errors,
            iterations=total_iters,
            solve_time_s=elapsed,
            message=_convergence_message(_expired(deadline)) if all_converged else "; ".join(messages),
            min_limit_margin=min_margin,
            candidates=tuple(final_candidates),
        )
        self.last_result = result
        logger.debug(
            "IK solve (%s): success=%s time=%.2fms iters=%d cands=%d max_pos=%.4fmm max_ori=%.4frad",
            cfg.backend,
            result.success,
            elapsed * 1000.0,
            total_iters,
            len(result.candidates),
            result.max_position_error * 1000.0,
            result.max_orientation_error,
        )
        return result

    # ------------------------------------------------------------------
    # Fast analytical-Jacobian Levenberg-Marquardt + nullspace backend
    # ------------------------------------------------------------------

    def _group_joint_indices(self, ee_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        key = tuple(ee_names)
        cached = self._group_index_cache.get(key)
        if cached is not None:
            return cached
        q_idx_set: set[int] = set()
        for name in key:
            q_idx_set.update(int(i) for i in self.kinematics.ee_q_indices[name])
        q_indices = np.array(sorted(q_idx_set), dtype=int)
        # Scalar 1-DOF joints have identical ordering in q and v.
        v_indices = np.array(
            [self.kinematics.joint_v_indices[self.kinematics.active_joint_names[i]] for i in q_indices],
            dtype=int,
        )
        result = (q_indices, v_indices)
        self._group_index_cache[key] = result
        return result

    @staticmethod
    def _within_group_tol(
        pos_errs: Mapping[str, float],
        ori_errs: Mapping[str, float],
        group_targets: Mapping[str, Pose],
        specs: Mapping[str, _TaskSpec],
        pos_tol: float,
        ori_tol: float,
    ) -> bool:
        for name in group_targets:
            spec = specs[name]
            if spec.pos_active and pos_errs[name] >= pos_tol:
                return False
            if spec.ori_active and ori_errs[name] >= ori_tol:
                return False
        return True

    def _eval_group_errors(
        self,
        q: np.ndarray,
        group_targets: Mapping[str, Pose],
        data: pin.Data,
        *,
        compute_jacobians: bool,
        v_indices: np.ndarray,
        need_residual: bool = True,
        task_specs: Mapping[str, _TaskSpec] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, float], dict[str, float], float]:
        kin = self.kinematics
        specs = self._default_task_specs if task_specs is None else task_specs
        build_residual = compute_jacobians or need_residual

        if compute_jacobians:
            pin.computeJointJacobians(kin.model, data, q)
            pin.updateFramePlacements(kin.model, data)
        else:
            pin.framesForwardKinematics(kin.model, data, q)

        base_id = kin.base_frame_id
        if kin._base_is_identity_pose:
            base_inv = None
        elif not kin._base_is_moving:
            base_inv = kin._static_base_inv
        else:
            base_inv = data.oMf[base_id].inverse()

        # Fast path for the most common single-EE uniform 6D pose case.
        if len(group_targets) == 1:
            (name, target), = group_targets.items()
            spec = specs[name]
            if spec.mode_kind == "cartesian" and spec.uniform_pos and spec.uniform_ori:
                ee_id = kin.ee_frame_ids[name]
                ee_pose = data.oMf[ee_id]
                cur = ee_pose if base_inv is None else base_inv * ee_pose
                e_p = target.position - cur.translation
                r_err = target.rotation @ cur.rotation.T
                e_r = pin.log3(r_err)
                p2 = float(e_p[0] * e_p[0] + e_p[1] * e_p[1] + e_p[2] * e_p[2])
                r2 = float(e_r[0] * e_r[0] + e_r[1] * e_r[1] + e_r[2] * e_r[2])
                w_p = float(spec.pos_weights[0])
                w_r = float(spec.ori_weights[0])
                task_cost = w_p * p2 + w_r * r2
                pos_errs = {name: math.sqrt(p2)}
                ori_errs = {name: math.sqrt(r2)}
                if not build_residual:
                    return np.empty(0, dtype=float), None, pos_errs, ori_errs, task_cost
                wp_s = float(spec.pos_sqrt[0])
                wr_s = float(spec.ori_sqrt[0])
                r_vec = np.empty(6, dtype=float)
                r_vec[:3] = wp_s * e_p
                r_vec[3:] = wr_s * e_r
                if not compute_jacobians:
                    return r_vec, None, pos_errs, ori_errs, task_cost
                jac = kin._relative_jacobian(
                    kin.model, data, base_id, ee_id, v_indices,
                    base_is_moving=kin._base_is_moving,
                    base_is_identity_rot=kin._base_is_identity_rot,
                )
                j_mat = np.empty((6, len(v_indices)), dtype=float)
                j_mat[:3] = wp_s * jac[:3]
                j_mat[3:] = wr_s * (pin.Jlog3(r_err) @ jac[3:])
                return r_vec, j_mat, pos_errs, ori_errs, task_cost

        residuals: list[np.ndarray] = []
        jac_blocks: list[np.ndarray] = []
        pos_errs = {}
        ori_errs = {}
        task_cost = 0.0

        for name, target in group_targets.items():
            spec = specs[name]
            ee_id = kin.ee_frame_ids[name]
            ee_pose = data.oMf[ee_id]
            cur = ee_pose if base_inv is None else base_inv * ee_pose

            # Position residual
            if spec.pos_active or spec.raw_pos_zero:
                e_p = target.position - cur.translation
                if spec.all_pos or spec.raw_pos_zero:
                    p2 = float(e_p[0] * e_p[0] + e_p[1] * e_p[1] + e_p[2] * e_p[2])
                    pos_errs[name] = math.sqrt(p2)
                    if spec.uniform_pos:
                        task_cost += float(spec.pos_weights[0]) * p2
                    elif spec.pos_active:
                        task_cost += float(np.dot(spec.pos_weights, e_p * e_p))
                else:
                    e_p_act = e_p[spec.pos_idx]
                    pos_errs[name] = math.sqrt(float(e_p_act @ e_p_act))
                    task_cost += float(np.dot(spec.pos_weights[spec.pos_idx], e_p_act * e_p_act))
            else:
                e_p = None
                pos_errs[name] = 0.0

            # Orientation residual
            r_err = None
            e_r = None
            e_2d = None
            yaw_err = 0.0
            if spec.mode_kind == "axis_free":
                if spec.ori_active:
                    e_2d, phi, _ = _axis_free_residual_and_jac(cur.rotation, target.rotation, None)
                    if spec.ori_idx.size == 2:
                        ori_errs[name] = phi
                        if spec.ori_weights[0] == spec.ori_weights[1]:
                            task_cost += float(spec.ori_weights[0]) * (phi * phi)
                        else:
                            task_cost += float(
                                spec.ori_weights[0] * e_2d[0] * e_2d[0]
                                + spec.ori_weights[1] * e_2d[1] * e_2d[1]
                            )
                    else:
                        e_2d_act = e_2d[spec.ori_idx]
                        ori_errs[name] = math.sqrt(float(e_2d_act @ e_2d_act))
                        task_cost += float(
                            np.dot(spec.ori_weights[spec.ori_idx], e_2d_act * e_2d_act)
                        )
                else:
                    ori_errs[name] = 0.0
            elif spec.mode_kind == "position_yaw":
                if spec.ori_active:
                    yaw_err, _ = base_yaw_residual_and_jac(cur.rotation, target.rotation, None)
                    ori_errs[name] = abs(yaw_err)
                    task_cost += float(spec.ori_weights[0]) * (yaw_err * yaw_err)
                else:
                    ori_errs[name] = 0.0
            elif spec.ori_active or spec.raw_ori_zero:
                # Geodesic rotation vector in base_frame: R_target = exp([e_r]_x) @ R_cur
                r_err = target.rotation @ cur.rotation.T
                e_r = pin.log3(r_err)
                if spec.all_ori or spec.raw_ori_zero:
                    r2 = float(e_r[0] * e_r[0] + e_r[1] * e_r[1] + e_r[2] * e_r[2])
                    ori_errs[name] = math.sqrt(r2)
                    if spec.uniform_ori:
                        task_cost += float(spec.ori_weights[0]) * r2
                    elif spec.ori_active:
                        task_cost += float(np.dot(spec.ori_weights, e_r * e_r))
                else:
                    e_r_act = e_r[spec.ori_idx]
                    ori_errs[name] = math.sqrt(float(e_r_act @ e_r_act))
                    task_cost += float(np.dot(spec.ori_weights[spec.ori_idx], e_r_act * e_r_act))
            else:
                ori_errs[name] = 0.0

            if build_residual:
                if spec.pos_active:
                    assert e_p is not None
                    if spec.uniform_pos:
                        residuals.append(float(spec.pos_sqrt[0]) * e_p)
                    elif spec.all_pos:
                        residuals.append(spec.pos_sqrt * e_p)
                    else:
                        residuals.append(spec.pos_sqrt * e_p[spec.pos_idx])
                if spec.ori_active:
                    if spec.mode_kind == "axis_free":
                        assert e_2d is not None
                        if spec.ori_idx.size == 2:
                            residuals.append(spec.ori_sqrt * e_2d)
                        else:
                            residuals.append(spec.ori_sqrt * e_2d[spec.ori_idx])
                    elif spec.mode_kind == "position_yaw":
                        residuals.append(np.array([float(spec.ori_sqrt[0]) * yaw_err], dtype=float))
                    else:
                        assert e_r is not None
                        if spec.uniform_ori:
                            residuals.append(float(spec.ori_sqrt[0]) * e_r)
                        elif spec.all_ori:
                            residuals.append(spec.ori_sqrt * e_r)
                        else:
                            residuals.append(spec.ori_sqrt * e_r[spec.ori_idx])

            if compute_jacobians:
                jac = kin._relative_jacobian(
                    kin.model, data, base_id, ee_id, v_indices,
                    base_is_moving=kin._base_is_moving,
                    base_is_identity_rot=kin._base_is_identity_rot,
                )
                if spec.pos_active:
                    if spec.uniform_pos:
                        jac_blocks.append(float(spec.pos_sqrt[0]) * jac[:3])
                    elif spec.all_pos:
                        jac_blocks.append(spec.pos_sqrt[:, None] * jac[:3])
                    else:
                        jac_blocks.append(spec.pos_sqrt[:, None] * jac[spec.pos_idx])
                if spec.ori_active:
                    if spec.mode_kind == "axis_free":
                        _, _, j_2d = _axis_free_residual_and_jac(
                            cur.rotation, target.rotation, jac[3:]
                        )
                        assert j_2d is not None
                        if spec.ori_idx.size == 2:
                            jac_blocks.append(spec.ori_sqrt[:, None] * j_2d)
                        else:
                            jac_blocks.append(spec.ori_sqrt[:, None] * j_2d[spec.ori_idx])
                    elif spec.mode_kind == "position_yaw":
                        _, j_yaw = base_yaw_residual_and_jac(
                            cur.rotation, target.rotation, jac[3:]
                        )
                        assert j_yaw is not None
                        jac_blocks.append(float(spec.ori_sqrt[0]) * j_yaw)
                    else:
                        assert r_err is not None
                        # R_err changes by a right perturbation -omega_base. J = -de/dq.
                        j_log = pin.Jlog3(r_err)
                        if spec.uniform_ori:
                            jac_blocks.append(float(spec.ori_sqrt[0]) * (j_log @ jac[3:]))
                        elif spec.all_ori:
                            jac_blocks.append(spec.ori_sqrt[:, None] * (j_log @ jac[3:]))
                        else:
                            jac_blocks.append(
                                spec.ori_sqrt[:, None] * (j_log[spec.ori_idx] @ jac[3:])
                            )

        if not build_residual:
            return np.empty(0, dtype=float), None, pos_errs, ori_errs, task_cost
        r_vec = residuals[0] if len(residuals) == 1 else np.concatenate(residuals)
        j_mat = (
            (jac_blocks[0] if len(jac_blocks) == 1 else np.vstack(jac_blocks))
            if compute_jacobians
            else None
        )
        return r_vec, j_mat, pos_errs, ori_errs, task_cost

    @staticmethod
    def _limit_margin(
        q: np.ndarray,
        q_indices: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        *,
        scales: np.ndarray | None = None,
    ) -> float:
        if q_indices.size == 0:
            return 0.0
        q_sub = q[q_indices]
        lo, hi = low[q_indices], high[q_indices]
        finite = np.isfinite(lo) & np.isfinite(hi)
        margins = np.minimum(q_sub - lo, hi - q_sub)
        if scales is not None:
            margins = margins / scales
        return float(np.min(margins, where=finite, initial=math.inf))

    def _limit_repulsion_gradient(
        self,
        q_sub: np.ndarray,
        low_sub: np.ndarray,
        high_sub: np.ndarray,
        *,
        scales: np.ndarray | None = None,
        finite: np.ndarray | None = None,
    ) -> np.ndarray:
        zone = self.ik_config.limit_repulsion_zone_rad
        if zone <= 0.0:
            return np.zeros_like(q_sub)
        if finite is None:
            finite = np.isfinite(low_sub) & np.isfinite(high_sub)
        if not finite.any():
            return np.zeros_like(q_sub)
        d_lo = q_sub - low_sub
        d_hi = high_sub - q_sub
        if scales is None:
            mask_lo = finite & (d_lo < zone)
            mask_hi = finite & (d_hi < zone)
            rep = np.zeros_like(q_sub)
            if mask_lo.any():
                dl_raw = d_lo[mask_lo]
                rep[mask_lo] += (zone - np.maximum(dl_raw, 1e-4)) / np.maximum(dl_raw, 0.03)
            if mask_hi.any():
                dh_raw = d_hi[mask_hi]
                rep[mask_hi] -= (zone - np.maximum(dh_raw, 1e-4)) / np.maximum(dh_raw, 0.03)
            return rep
        zone_v = zone * scales
        mask_lo = finite & (d_lo < zone_v)
        mask_hi = finite & (d_hi < zone_v)
        rep = np.zeros_like(q_sub)
        if mask_lo.any():
            s_lo = scales[mask_lo]
            dl_raw = d_lo[mask_lo]
            rep[mask_lo] += s_lo * (zone_v[mask_lo] - np.maximum(dl_raw, 1e-4 * s_lo)) / np.maximum(dl_raw, 0.03 * s_lo)
        if mask_hi.any():
            s_hi = scales[mask_hi]
            dh_raw = d_hi[mask_hi]
            rep[mask_hi] -= s_hi * (zone_v[mask_hi] - np.maximum(dh_raw, 1e-4 * s_hi)) / np.maximum(dh_raw, 0.03 * s_hi)
        return rep

    def _polish_limit_margin(
        self,
        q_start: np.ndarray,
        group_targets: Mapping[str, Pose],
        q_indices: np.ndarray,
        v_indices: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        *,
        pos_tol: float,
        ori_tol: float,
        steps: int = 8,
        deadline: float | None = None,
        task_specs: Mapping[str, _TaskSpec] | None = None,
        joint_scales: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, float], dict[str, float], float]:
        cfg = self.ik_config
        specs = self._default_task_specs if task_specs is None else task_specs
        scales = self._group_joint_scales(q_indices) if joint_scales is None else joint_scales
        inv_scales = None if scales is None else (1.0 / scales)
        data = self.kinematics.get_data()
        q = q_start.copy()
        n = len(q_indices)
        eye_n = np.eye(n, dtype=float)
        reg_diag = 1e-5 * eye_n if inv_scales is None else np.diag(1e-5 * (inv_scales * inv_scales))
        snap_diag = 1e-6 * eye_n if inv_scales is None else np.diag(1e-6 * (inv_scales * inv_scales))
        low_sub = low[q_indices]
        high_sub = high[q_indices]
        finite = np.isfinite(low_sub) & np.isfinite(high_sub)
        midpoint = 0.5 * (low_sub[finite] + high_sub[finite])

        _, _, best_pe, best_oe, best_cost = self._eval_group_errors(
            q, group_targets, data, compute_jacobians=False, v_indices=v_indices, task_specs=specs
        )
        best_q = q.copy()
        best_margin = self._limit_margin(q, q_indices, low, high, scales=scales)

        for _ in range(steps):
            if _expired(deadline) or best_margin >= cfg.desired_limit_margin_rad + 0.05:
                break
            r_vec, j_mat, _, _, _ = self._eval_group_errors(
                q, group_targets, data, compute_jacobians=True, v_indices=v_indices, task_specs=specs
            )
            assert j_mat is not None
            if n <= j_mat.shape[0]:
                break
            jt_j_raw = j_mat.T @ j_mat
            jt_j = jt_j_raw + reg_diag
            dq_corr = _spd_solve(jt_j, j_mat.T @ r_vec)
            if dq_corr is None:
                break
            q_sub = q[q_indices]
            sec = 0.25 * self._limit_repulsion_gradient(
                q_sub, low_sub, high_sub, scales=scales, finite=finite
            )
            sec[finite] += 0.04 * (midpoint - q_sub[finite])
            proj_part = _spd_solve(jt_j, jt_j_raw @ sec)
            if proj_part is None:
                break
            dq_null = sec - proj_part
            n_norm = (
                float(np.linalg.norm(dq_null))
                if inv_scales is None
                else float(np.linalg.norm(dq_null * inv_scales))
            )
            if n_norm < 1e-5:
                break
            if n_norm > 0.14:
                dq_null *= 0.14 / n_norm

            improved = False
            for alpha in (1.0, 0.5, 0.25):
                if _expired(deadline):
                    break
                q_try = q.copy()
                q_try[q_indices] = np.clip(q_sub + dq_corr + alpha * dq_null, low_sub, high_sub)
                r_c, j_c, _, _, _ = self._eval_group_errors(
                    q_try, group_targets, data, compute_jacobians=True, v_indices=v_indices, task_specs=specs
                )
                if _expired(deadline):
                    break
                assert j_c is not None
                dq_snap = _spd_solve(j_c.T @ j_c + snap_diag, j_c.T @ r_c)
                if dq_snap is not None:
                    q_try[q_indices] = np.clip(q_try[q_indices] + dq_snap, low_sub, high_sub)
                _, _, pe_c, oe_c, cost_c = self._eval_group_errors(
                    q_try, group_targets, data, compute_jacobians=False, v_indices=v_indices, task_specs=specs
                )
                m_try = self._limit_margin(q_try, q_indices, low, high, scales=scales)
                if (
                    self._within_group_tol(pe_c, oe_c, group_targets, specs, pos_tol, ori_tol)
                    and m_try > best_margin + 1e-4
                ):
                    q = q_try
                    best_q, best_pe, best_oe, best_cost, best_margin = (
                        q_try.copy(), pe_c, oe_c, cost_c, m_try
                    )
                    improved = True
                    break
            if not improved:
                break
        return best_q, best_pe, best_oe, best_cost

    def _sample_nullspace_branches(
        self,
        q_base: np.ndarray,
        group_targets: Mapping[str, Pose],
        q_indices: np.ndarray,
        v_indices: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        *,
        pos_tol: float,
        ori_tol: float,
        step_rad: float = 0.16,
        steps_per_dir: int = 8,
        deadline: float | None = None,
        task_specs: Mapping[str, _TaskSpec] | None = None,
        joint_scales: np.ndarray | None = None,
    ) -> list[_GroupCandidate]:
        """Walk along the exact SVD nullspace manifold at constant target pose."""
        specs = self._default_task_specs if task_specs is None else task_specs
        scales = self._group_joint_scales(q_indices) if joint_scales is None else joint_scales
        inv_scales = None if scales is None else (1.0 / scales)
        data = self.kinematics.get_data()
        n = len(q_indices)
        low_sub = low[q_indices]
        high_sub = high[q_indices]
        snap_diag = (
            1e-5 * np.eye(n, dtype=float)
            if inv_scales is None
            else np.diag(1e-5 * (inv_scales * inv_scales))
        )
        samples: list[_GroupCandidate] = []

        _, j0, _, _, _ = self._eval_group_errors(
            q_base, group_targets, data, compute_jacobians=True, v_indices=v_indices, task_specs=specs
        )
        assert j0 is not None
        null_dim = n - j0.shape[0]
        if null_dim <= 0:
            return samples
        j0_s = j0 if scales is None else (j0 * scales[None, :])
        try:
            _, _, vt0 = np.linalg.svd(j0_s, full_matrices=True)
        except np.linalg.LinAlgError:
            return samples

        basis_count = min(null_dim, 2)
        for basis_idx in range(1, basis_count + 1):
            v0 = vt0[-basis_idx]
            for direction in (1.0, -1.0):
                q_curr = q_base.copy()
                v_prev = direction * v0
                for _ in range(steps_per_dir):
                    if _expired(deadline):
                        return samples
                    q_try = q_curr.copy()
                    step_vec = step_rad * v_prev if scales is None else (step_rad * scales * v_prev)
                    q_try[q_indices] = np.clip(q_curr[q_indices] + step_vec, low_sub, high_sub)
                    diff = q_try[q_indices] - q_curr[q_indices]
                    diff_norm = float(np.linalg.norm(diff if inv_scales is None else diff * inv_scales))
                    if diff_norm < 1e-4:
                        break
                    snapped = False
                    pe_c: dict[str, float] = {}
                    oe_c: dict[str, float] = {}
                    for _ in range(3):
                        if _expired(deadline):
                            return samples
                        r_c, j_c, pe_c, oe_c, _ = self._eval_group_errors(
                            q_try, group_targets, data, compute_jacobians=True, v_indices=v_indices, task_specs=specs
                        )
                        assert j_c is not None
                        if self._within_group_tol(pe_c, oe_c, group_targets, specs, pos_tol, ori_tol):
                            snapped = True
                            break
                        dq_snap = _spd_solve(j_c.T @ j_c + snap_diag, j_c.T @ r_c)
                        if dq_snap is None:
                            break
                        q_try[q_indices] = np.clip(q_try[q_indices] + dq_snap, low_sub, high_sub)
                    if _expired(deadline):
                        return samples
                    if not snapped:
                        _, _, pe_c, oe_c, _ = self._eval_group_errors(
                            q_try, group_targets, data, compute_jacobians=False, v_indices=v_indices, task_specs=specs
                        )
                        snapped = self._within_group_tol(pe_c, oe_c, group_targets, specs, pos_tol, ori_tol)
                    step_moved = q_try[q_indices] - q_curr[q_indices]
                    max_moved = float(
                        np.max(np.abs(step_moved if inv_scales is None else step_moved * inv_scales))
                    )
                    if not snapped or max_moved < 0.02:
                        break
                    q_curr = q_try
                    samples.append(
                        (
                            q_curr.copy(),
                            pe_c,
                            oe_c,
                            self._limit_margin(q_curr, q_indices, low, high, scales=scales),
                        )
                    )
                    _, j_n, _, _, _ = self._eval_group_errors(
                        q_curr, group_targets, data, compute_jacobians=True, v_indices=v_indices, task_specs=specs
                    )
                    assert j_n is not None
                    j_n_s = j_n if scales is None else (j_n * scales[None, :])
                    try:
                        _, _, vt_n = np.linalg.svd(j_n_s, full_matrices=True)
                    except np.linalg.LinAlgError:
                        break
                    # Pick the new nullspace unit vector most aligned with v_prev.
                    null_basis = vt_n[-null_dim:]
                    proj = null_basis @ v_prev
                    v_next = null_basis.T @ proj
                    v_norm = float(np.linalg.norm(v_next))
                    if v_norm < 1e-6:
                        break
                    v_prev = v_next / v_norm
        return samples

    def _run_lm_attempt(
        self,
        group_targets: Mapping[str, Pose],
        q_seed: np.ndarray,
        q_anchor: np.ndarray,
        q_indices: np.ndarray,
        v_indices: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        *,
        max_iter: int,
        pos_tol: float,
        ori_tol: float,
        deadline: float | None = None,
        damping_mode: str | None = None,
        trust_region_step: float | str | None | EllipsisType = ...,
        step_cap: float | None = None,
        proximal_weight: float = 0.0,
        damping_init: float | None = None,
        stagnation_window: int | None = None,
        stagnation_ratio: float = 0.95,
        task_specs: Mapping[str, _TaskSpec] | None = None,
        joint_scales: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int, bool, dict[str, float], dict[str, float], float]:
        """Minimize the regularized objective, returning only the task cost for ranking."""
        cfg = self.ik_config
        specs = self._default_task_specs if task_specs is None else task_specs
        scales = self._group_joint_scales(q_indices) if joint_scales is None else joint_scales
        inv_scales = None if scales is None else (1.0 / scales)
        inv_scales_sq = None if inv_scales is None else (inv_scales * inv_scales)
        scales_sq = None if scales is None else (scales * scales)

        mode = cfg.damping_mode if damping_mode is None else damping_mode
        step = cfg.trust_region_step if trust_region_step is ... else trust_region_step
        adaptive = step == "auto"
        delta = _resolve_trust_region_step(step, step_cap)
        delta_min = 0.5 if step_cap is None else 0.12
        delta_max = 2.5 if step_cap is None else max(0.12, min(0.5, step_cap))
        data = self.kinematics.get_data()
        q = q_seed.copy()
        q_nom_sub = self.kinematics.nominal_q[q_indices]
        q_anc_sub = q_anchor[q_indices]
        low_sub = low[q_indices]
        high_sub = high[q_indices]
        n = len(q_indices)
        is_full_q = n == self.nq and (n == 0 or (q_indices[0] == 0 and q_indices[-1] == n - 1))
        finite_bounds = np.isfinite(low_sub) & np.isfinite(high_sub)
        any_finite_bounds = bool(np.any(finite_bounds))
        rep_zone = cfg.limit_repulsion_zone_rad
        rep_zone_vec = None if scales is None else (rep_zone * scales)
        low_guard = low_sub + 1e-9
        high_guard = high_sub - 1e-9

        lam = cfg.damping_init if damping_init is None else damping_init
        r_vec, j_mat, pos_errs, ori_errs, task_cost = self._eval_group_errors(
            q, group_targets, data, compute_jacobians=True, v_indices=v_indices, task_specs=specs
        )
        assert j_mat is not None

        def _within_tol(pe: Mapping[str, float], oe: Mapping[str, float]) -> bool:
            return self._within_group_tol(pe, oe, group_targets, specs, pos_tol, ori_tol)

        initial_ok = _within_tol(pos_errs, ori_errs)
        if initial_ok or not n:
            return q, 0, initial_ok, pos_errs, ori_errs, task_cost

        if mode == "fixed":
            damping_diag = np.ones(n, dtype=float) if inv_scales_sq is None else inv_scales_sq.copy()
        else:
            damping_diag = np.zeros(n, dtype=float)
        use_nullspace = proximal_weight == 0.0 and n > j_mat.shape[0] and (
            cfg.posture_weight > 0.0 or cfg.smooth_weight > 0.0 or cfg.limit_repulsion_weight > 0.0
        )
        null_scales = (1.0, 0.0) if mode == "fixed" else (1.0, 0.5, 0.0)
        rhs2 = np.empty((n, 2), dtype=float) if use_nullspace else None
        diag_stride = n + 1
        win_cost = task_cost
        iters = 0
        for iters in range(1, max_iter + 1):
            if _expired(deadline):
                break
            q_sub = q if is_full_q else q[q_indices]
            jt_j = j_mat.T @ j_mat
            jt_r = j_mat.T @ r_vec
            # The pull toward the anchor must not affect the damping scale.
            if mode != "fixed":
                diag_task = jt_j.diagonal()
                if scales_sq is None:
                    max_diag = max(1.0, float(diag_task.max()))
                    if mode == "relative":
                        damping_diag.fill(max_diag)
                    else:
                        np.maximum(diag_task, 1e-6 * max_diag, out=damping_diag)
                else:
                    max_diag = max(1.0, float((diag_task * scales_sq).max()))
                    if mode == "relative":
                        np.multiply(max_diag, inv_scales_sq, out=damping_diag)
                    else:
                        np.maximum(diag_task, (1e-6 * max_diag) * inv_scales_sq, out=damping_diag)

            cost = task_cost
            sec_grad = None
            if proximal_weight > 0.0:
                anchor_delta = q_anc_sub - q_sub
                if inv_scales_sq is None:
                    cost += proximal_weight * float(anchor_delta @ anchor_delta)
                    jt_j.flat[::diag_stride] += proximal_weight
                    jt_r += proximal_weight * anchor_delta
                else:
                    pw = proximal_weight * inv_scales_sq
                    cost += float(anchor_delta @ (pw * anchor_delta))
                    jt_j.flat[::diag_stride] += pw
                    jt_r += pw * anchor_delta
            elif use_nullspace:
                sec_grad = (
                    cfg.posture_weight * (q_nom_sub - q_sub)
                    + cfg.smooth_weight * (q_anc_sub - q_sub)
                )
                if cfg.limit_repulsion_weight > 0.0 and rep_zone > 0.0 and any_finite_bounds:
                    if rep_zone_vec is None:
                        near_bound = bool(
                            (finite_bounds & ((q_sub - low_sub < rep_zone) | (high_sub - q_sub < rep_zone))).any()
                        )
                    else:
                        near_bound = bool(
                            (finite_bounds & ((q_sub - low_sub < rep_zone_vec) | (high_sub - q_sub < rep_zone_vec))).any()
                        )
                    if near_bound:
                        sec_grad = sec_grad + cfg.limit_repulsion_weight * self._limit_repulsion_gradient(
                            q_sub, low_sub, high_sub, scales=scales, finite=finite_bounds
                        )

            at_low = q_sub <= low_guard
            at_high = q_sub >= high_guard
            any_at_bound = bool(at_low.any() or at_high.any())
            jt_j_sec = (jt_j @ sec_grad) if sec_grad is not None else None

            accepted = False
            while lam <= cfg.damping_max and not _expired(deadline):
                h_mat = jt_j.copy()
                h_mat.flat[::diag_stride] += lam * damping_diag
                null_step = None
                ns_full = None
                if sec_grad is not None:
                    assert rhs2 is not None and jt_j_sec is not None
                    rhs2[:, 0] = jt_r
                    rhs2[:, 1] = jt_j_sec
                    sol = _spd_solve(h_mat, rhs2)
                    if sol is None:
                        lam *= 10.0
                        continue
                    dq_task = sol[:, 0]
                    ns_full = sec_grad - sol[:, 1]
                else:
                    dq_task = _spd_solve(h_mat, jt_r)
                    if dq_task is None:
                        lam *= 10.0
                        continue

                # Active-set re-solve when variables are pinned against bounds and pushing outward.
                if any_at_bound:
                    blocked = (at_low & (dq_task < 0.0)) | (at_high & (dq_task > 0.0))
                else:
                    blocked = None
                if blocked is not None and blocked.any():
                    if blocked.all():
                        break
                    free = ~blocked
                    h_free = h_mat[free][:, free]
                    jt_j_free = jt_j[free][:, free]
                    jr_free = jt_r[free]
                    dq_free = _spd_solve(h_free, jr_free)
                    if dq_free is None:
                        lam *= 10.0
                        continue
                    if mode != "fixed" and proximal_weight == 0.0:
                        # Refine the free step once to reduce damping bias at a pinned joint.
                        ref = _spd_solve(h_free, jr_free - jt_j_free @ dq_free)
                        if ref is not None:
                            dq_free = dq_free + ref
                    dq_task = np.zeros(n, dtype=float)
                    dq_task[free] = dq_free
                    if sec_grad is not None:
                        sec_free = sec_grad[free]
                        ns_f = _spd_solve(h_free, jt_j_free @ sec_free)
                        if ns_f is None:
                            lam *= 10.0
                            continue
                        null_step = np.zeros(n, dtype=float)
                        null_step[free] = sec_free - ns_f
                else:
                    null_step = ns_full

                if null_step is not None:
                    if inv_scales is None:
                        step_norm = math.sqrt(float(null_step @ null_step))
                    else:
                        ns_s = null_step * inv_scales
                        step_norm = math.sqrt(float(ns_s @ ns_s))
                    if step_norm > 0.2:
                        null_step *= 0.2 / step_norm

                # Backtrack the secondary motion before abandoning it for a task-only trial.
                trial_alphas = null_scales if null_step is not None else (0.0,)
                for alpha in trial_alphas:
                    if _expired(deadline):
                        return q, iters, False, pos_errs, ori_errs, task_cost
                    dq = dq_task
                    if alpha and null_step is not None:
                        dq = dq_task + alpha * null_step
                    if step is not None:
                        dn = float(np.abs(dq if inv_scales is None else dq * inv_scales).max())
                    else:
                        dn = 0.0
                    step_capped = dn > delta
                    if step_capped:
                        dq = dq * (delta / dn)
                    trial_sub = np.clip(q_sub + dq, low_sub, high_sub)
                    dq_eff = trial_sub - q_sub
                    if not alpha:
                        eff_sq = (
                            float(dq_eff @ dq_eff)
                            if inv_scales is None
                            else float((dq_eff * inv_scales) @ (dq_eff * inv_scales))
                        )
                        if eff_sq < 1e-24:
                            return q, iters, False, pos_errs, ori_errs, task_cost
                    if is_full_q:
                        q_trial = trial_sub
                    else:
                        q_trial = q.copy()
                        q_trial[q_indices] = trial_sub
                    _, _, pe_t, oe_t, task_t = self._eval_group_errors(
                        q_trial,
                        group_targets,
                        data,
                        compute_jacobians=False,
                        v_indices=v_indices,
                        need_residual=False,
                        task_specs=specs,
                    )
                    cost_t = task_t
                    if proximal_weight > 0.0:
                        anchor_delta = q_anc_sub - trial_sub
                        if inv_scales_sq is None:
                            cost_t += proximal_weight * float(anchor_delta @ anchor_delta)
                        else:
                            cost_t += proximal_weight * float(anchor_delta @ (inv_scales_sq * anchor_delta))
                    if cost_t < cost or (
                        alpha and _within_tol(pe_t, oe_t)
                        and cost_t <= cost * 1.05 + 1e-12
                        and self._limit_margin(q_trial, q_indices, low, high, scales=scales)
                        > self._limit_margin(q, q_indices, low, high, scales=scales)
                    ):
                        q, pos_errs, ori_errs, task_cost = q_trial, pe_t, oe_t, task_t
                        if adaptive and not alpha:
                            # Predict the full squared-cost reduction after box projection.
                            pred = float(dq_eff @ (2.0 * jt_r - jt_j @ dq_eff))
                            rho = (cost - cost_t) / pred if pred > 1e-18 else 0.0
                            if rho > 0.75:
                                if step_capped:
                                    delta = min(delta_max, 2.0 * delta)
                                lam = max(cfg.damping_min, lam * 0.25)
                            elif rho >= 0.25:
                                lam = max(cfg.damping_min, lam * 0.35)
                            else:
                                delta = max(delta_min, 0.5 * delta)
                                lam = max(cfg.damping_min, lam * 0.35)
                        else:
                            lam = max(cfg.damping_min, lam * 0.35)
                        accepted = True
                        break
                if accepted:
                    break
                lam *= 5.0
                if adaptive and (step_capped or dn > delta_min):
                    delta = max(delta_min, 0.5 * delta)

            if not accepted or _expired(deadline):
                break

            if _within_tol(pos_errs, ori_errs):
                if (
                    cfg.desired_limit_margin_rad > 0.0
                    and n > j_mat.shape[0]
                    and self._limit_margin(q, q_indices, low, high, scales=scales) < cfg.desired_limit_margin_rad
                ):
                    q, pos_errs, ori_errs, task_cost = self._polish_limit_margin(
                        q,
                        group_targets,
                        q_indices,
                        v_indices,
                        low,
                        high,
                        pos_tol=pos_tol,
                        ori_tol=ori_tol,
                        deadline=deadline,
                        task_specs=specs,
                        joint_scales=scales,
                    )
                return q, iters, True, pos_errs, ori_errs, task_cost

            if (
                stagnation_window is not None
                and proximal_weight == 0.0
                and iters % stagnation_window == 0
            ):
                far_from_tol = any(
                    (specs[k].pos_active and pos_errs[k] > 5.0 * pos_tol)
                    or (specs[k].ori_active and ori_errs[k] > 5.0 * ori_tol)
                    for k in group_targets
                )
                if far_from_tol and task_cost > stagnation_ratio * win_cost:
                    break
                win_cost = task_cost

            if iters == max_iter:
                break
            r_vec, j_mat, pos_errs, ori_errs, task_cost = self._eval_group_errors(
                q, group_targets, data, compute_jacobians=True, v_indices=v_indices, task_specs=specs
            )
            assert j_mat is not None

        return q, iters, _within_tol(pos_errs, ori_errs), pos_errs, ori_errs, task_cost

    def _solve_group_lm(
        self,
        group_targets: Mapping[str, Pose],
        q_base: np.ndarray,
        q_anchor: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        *,
        max_iter: int,
        pos_tol: float,
        ori_tol: float,
        max_restarts: int,
        diversity: bool = False,
        step_cap: float | None = None,
        wrap_cap: float | None = None,
        max_candidates: int = 8,
        deadline: float | None = None,
        rng_seed: int | None = 42,
        task_specs: Mapping[str, _TaskSpec] | None = None,
        phys_low: np.ndarray | None = None,
        phys_high: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray,
        int,
        bool,
        dict[str, float],
        dict[str, float],
        str,
        list[_GroupCandidate],
    ]:
        q_indices, v_indices = self._group_joint_indices(tuple(group_targets.keys()))
        specs = self._default_task_specs if task_specs is None else task_specs
        scales = self._group_joint_scales(q_indices)
        inv_scales = None if scales is None else (1.0 / scales)

        cfg = self.ik_config
        kin = self.kinematics
        eff_phys_low = kin.lower_limits if phys_low is None else phys_low
        eff_phys_high = kin.upper_limits if phys_high is None else phys_high
        wrapped = self._wrapped_mask(eff_phys_low, eff_phys_high)
        check_gap = wrap_cap is None and cfg.wrap_full_turn_joints and np.any(
            wrapped & (eff_phys_high - eff_phys_low < math.tau)
        )
        fallback = step_cap is not None and cfg.proximal_fallback and not diversity
        if step_cap is not None:
            q_base = np.clip(q_base, low, high)

        def restart_seeds() -> Iterator[np.ndarray]:
            # Generate lazily so large restart counts never delay the first attempt.
            yield q_base
            remaining = max(max_restarts, 6) if diversity else max_restarts
            if remaining < 1:
                return
            lo, hi = low[q_indices], high[q_indices]
            # Use one finite sampling interval even when LM can cross the seam.
            unbounded = ~np.isfinite(lo) | ~np.isfinite(hi)
            if unbounded.any():
                idx = q_indices[unbounded]
                lo[unbounded] = np.where(kin.continuous_mask[idx], -math.pi, eff_phys_low[idx])
                hi[unbounded] = np.where(kin.continuous_mask[idx], math.pi, eff_phys_high[idx])
            inset = 0.15 * (hi - lo) if fallback else 0.0
            nominal = np.clip(kin.nominal_q[q_indices], lo + inset, hi - inset)
            for sub in (nominal, 0.5 * (lo + hi)):
                # The midpoint of an unclipped step box is already the primary seed.
                if fallback and np.max(np.abs(sub - q_base[q_indices])) < 1e-12:
                    continue
                seed = q_base.copy()
                seed[q_indices] = sub
                yield seed
                remaining -= 1
                if not remaining:
                    return
            rng = np.random.default_rng(rng_seed)
            for _ in range(remaining):
                rnd = q_base.copy()
                rnd[q_indices] = lo + rng.uniform(0.15, 0.85, size=len(q_indices)) * (hi - lo)
                yield rnd

        best_q = q_base.copy()
        best_pos: dict[str, float] = {}
        best_ori: dict[str, float] = {}
        best_cost = float("inf")
        total_iters = 0
        converged_raw: list[_GroupCandidate] = []

        def record_candidate(
            q: np.ndarray, ok: bool, pe: dict[str, float], oe: dict[str, float],
            cost: float = math.inf, margin: float | None = None,
        ) -> tuple[np.ndarray, bool]:
            nonlocal best_q, best_pos, best_ori, best_cost
            q_cand = self._wrap_angles_for_limits(
                q, wrapped, q_anchor, wrap_cap, phys_low=eff_phys_low, phys_high=eff_phys_high
            )
            if check_gap and not np.array_equal(q_cand, q):
                # Clamping a rounded full-turn limit can matter at tight tolerances.
                _, _, pe, oe, cost = self._eval_group_errors(
                    q_cand, group_targets, kin.get_data(), compute_jacobians=False,
                    v_indices=v_indices, task_specs=specs,
                )
                ok = self._within_group_tol(pe, oe, group_targets, specs, pos_tol, ori_tol)
            if cost < best_cost:
                best_q, best_pos, best_ori, best_cost = q_cand, pe, oe, cost
            if ok:
                if margin is None:
                    margin = self._limit_margin(q_cand, q_indices, low, high, scales=scales)
                converged_raw.append((q_cand, pe, oe, margin))
            return q_cand, ok

        def attempt(
            seed: np.ndarray,
            iterations: int,
            *,
            mode: str = cfg.damping_mode,
            step: float | str | None = cfg.trust_region_step,
            weight: float = 0.0,
            init: float | None = None,
            stagnation_window: int | None = None,
        ) -> tuple[np.ndarray, bool]:
            nonlocal total_iters
            q_cand, iters, ok, pe, oe, cost = self._run_lm_attempt(
                group_targets, seed, q_anchor, q_indices, v_indices, low, high,
                max_iter=iterations, pos_tol=pos_tol, ori_tol=ori_tol, deadline=deadline,
                damping_mode=mode, trust_region_step=step, step_cap=step_cap,
                proximal_weight=weight, damping_init=init,
                stagnation_window=stagnation_window,
                task_specs=specs, joint_scales=scales,
            )
            total_iters += iters
            return record_candidate(q_cand, ok, pe, oe, cost)

        use_stagnation = step_cap is None and not diversity and max_restarts > 0
        for i, seed in enumerate(restart_seeds()):
            if _expired(deadline):
                break
            if not fallback or i == 0:
                if fallback:
                    att_iters, stag_win = min(max_iter, 45), None
                elif use_stagnation and i < max_restarts:
                    att_iters, stag_win = min(max_iter, 40), 8
                else:
                    att_iters, stag_win = max_iter, None
                _, ok = attempt(seed, att_iters, stagnation_window=stag_win)
                if _expired(deadline) or not q_indices.size:
                    break
                if ok and not diversity:
                    q, pe, oe, margin = converged_raw[-1]
                    if fallback or margin >= cfg.desired_limit_margin_rad or wrapped[q_indices].all():
                        return q, total_iters, True, pe, oe, "converged", [converged_raw[-1]]
                if not fallback:
                    continue

            # Pull toward the original posture, then remove the bias for exact polish.
            # Interior restarts use a weaker pull so they can explore other branches.
            task_scale = max(cfg.pos_weight, cfg.ori_weight, 1.0)
            iterations = min(max_iter, 60)
            limit = _resolve_trust_region_step(cfg.trust_region_step, step_cap)
            pulled, ok = attempt(
                seed, iterations, mode="relative", step=min(limit, 0.06),
                weight=(1e-6 if i == 0 else 1e-7) * task_scale,
                init=min(cfg.damping_max, max(cfg.damping_init, 1e-2)),
            )
            if ok or _expired(deadline):
                break
            _, ok = attempt(pulled, iterations, mode="marquardt", step=min(limit, 0.04))
            if ok or _expired(deadline):
                break

        if diversity and converged_raw and not _expired(deadline):
            sweep_bases = [converged_raw[0][0]]
            for cq, _, _, _ in converged_raw[1:]:
                diff = cq[q_indices] - sweep_bases[0][q_indices]
                if float(np.max(np.abs(diff if inv_scales is None else diff * inv_scales))) >= 0.35:
                    sweep_bases.append(cq)
                    break
            for base_q in sweep_bases:
                if _expired(deadline):
                    break
                branches = self._sample_nullspace_branches(
                    base_q, group_targets, q_indices, v_indices, low, high,
                    pos_tol=pos_tol, ori_tol=ori_tol, deadline=deadline,
                    task_specs=specs, joint_scales=scales,
                )
                for cq, pe, oe, margin in branches:
                    record_candidate(cq, True, pe, oe, margin=margin)

        timed_out = _expired(deadline)
        if timed_out and not converged_raw:
            return best_q, total_iters, False, best_pos, best_ori, "timeout", []

        if converged_raw:
            desired = self.ik_config.desired_limit_margin_rad

            def _rank(item: _GroupCandidate) -> tuple[int, float, float]:
                cq, _, _, margin = item
                diff = cq[q_indices] - q_anchor[q_indices]
                delta = float(np.sum(np.abs(diff if inv_scales is None else diff * inv_scales)))
                if margin >= desired:
                    return (0, delta, -margin)
                if margin >= 0.5 * desired:
                    return (1, -margin, delta)
                return (2, -margin, delta)

            ranked = sorted(converged_raw, key=_rank)
            unique: list[_GroupCandidate] = []
            for item in ranked:
                cq = item[0]
                if all(
                    float(
                        np.max(
                            np.abs(
                                (cq[q_indices] - ex[0][q_indices])
                                if inv_scales is None
                                else (cq[q_indices] - ex[0][q_indices]) * inv_scales
                            )
                        )
                    ) >= 0.12
                    for ex in unique
                ):
                    unique.append(item)
                if len(unique) >= max_candidates:
                    break
            best_cand = unique[0]
            return (
                best_cand[0],
                total_iters,
                True,
                best_cand[1],
                best_cand[2],
                _convergence_message(timed_out),
                unique,
            )

        return (
            best_q,
            total_iters,
            False,
            best_pos,
            best_ori,
            (
                f"did not meet tolerance (pos_err={max(best_pos.values(), default=0.0):.4g}m, "
                f"ori_err={max(best_ori.values(), default=0.0):.4g}rad)"
            ),
            [],
        )

    # ------------------------------------------------------------------
    # Optional CasADi + IPOPT backend with singularity-free Frobenius cost
    # ------------------------------------------------------------------

    def _cache_dir(self) -> Path:
        if self.ik_config.cache_dir is not None:
            return self.ik_config.cache_dir
        return Path(__file__).resolve().parent / ".casadi_cache"

    def _so_path_for_group(self, group: tuple[str, ...]) -> Path:
        cfg = self.ik_config
        fp = self.kinematics.config_fingerprint()
        # Hash full-precision settings so the filename is also a valid C identifier.
        settings = (
            group, cfg.pos_weight, cfg.ori_weight,
            cfg.posture_weight, cfg.smooth_weight, cfg.max_iterations,
        )
        tag = hashlib.sha256(repr(settings).encode("utf-8")).hexdigest()[:16]
        return self._cache_dir() / f"ik_solver_{fp}_{tag}.so"

    def _init_casadi_backends(self) -> None:
        try:
            import casadi  # noqa: F401
            from pinocchio import casadi as cpin  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "CasADi backend requires 'casadi' and Pinocchio with CasADi support. "
                "Use PositionIKConfig(backend='lm') for the fast pure-Pinocchio solver."
            ) from exc

        for group in self.kinematics.ee_groups:
            so_path = self._so_path_for_group(group)
            if self.ik_config.use_so and so_path.is_file():
                import casadi

                logger.info("Loading cached CasADi solver from %s", so_path)
                self._casadi_solvers[group] = casadi.external(f"ik_{'_'.join(group)}", str(so_path))
            else:
                self._casadi_solvers[group] = self._build_casadi_group_solver(group)

    def _build_casadi_group_solver(self, group: tuple[str, ...]) -> Any:
        import casadi
        from pinocchio import casadi as cpin

        cfg = self.ik_config
        cmodel = cpin.Model(self.kinematics.model)
        cdata = cmodel.createData()
        nq = self.kinematics.nq

        indices = self._group_joint_indices(group)[0].tolist()
        q_sub = casadi.SX.sym("q_sub", len(indices))
        q_init = casadi.SX.sym("q_init", nq)
        # Other groups enter FK as fixed parameters, never as decision variables.
        q = casadi.SX(q_init)
        q[indices] = q_sub
        q_nom = casadi.DM(self.kinematics.nominal_q[indices])

        cpin.forwardKinematics(cmodel, cdata, q)
        cpin.updateFramePlacement(cmodel, cdata, self.kinematics.base_frame_id)
        base_inv = cdata.oMf[self.kinematics.base_frame_id].inverse()

        target_syms: list[Any] = []
        cost = (
            cfg.posture_weight * casadi.sumsqr(q_sub - q_nom)
            + cfg.smooth_weight * casadi.sumsqr(q_sub - q_init[indices])
        )

        for name in group:
            ee_id = self.kinematics.ee_frame_ids[name]
            cpin.updateFramePlacement(cmodel, cdata, ee_id)
            t_pos = casadi.SX.sym(f"{name}_pos", 3)
            t_rot = casadi.SX.sym(f"{name}_rot", 3, 3)
            target_syms.extend((t_pos, t_rot))

            cur = base_inv * cdata.oMf[ee_id]
            e_p = cur.translation - t_pos
            # Smooth Frobenius rotation error on SO(3): 0.5 * ||R - R_t||_F^2 (no log3 singularity at pi).
            e_r_frob = cur.rotation - t_rot
            cost += cfg.pos_weight * casadi.sumsqr(e_p) + 0.5 * cfg.ori_weight * casadi.sumsqr(e_r_frob)

        params = [*target_syms, q_init]
        p_vec = casadi.vertcat(*(casadi.vec(s) for s in params))
        nlp = {"x": q_sub, "f": cost, "p": p_vec}

        opts: dict[str, Any] = {
            "ipopt": {
                "print_level": 0,
                "max_iter": cfg.max_iterations,
                "bound_relax_factor": 0.0,
                "tol": 1e-5,
                "acceptable_tol": 1e-4,
                "linear_solver": "mumps",
            },
            "print_time": False,
            "expand": True,
            "jit": cfg.jit,
            "compiler": "shell",
            "jit_options": {"flags": ["-O3"], "verbose": False},
        }
        solver = casadi.nlpsol(f"nlp_{'_'.join(group)}", "ipopt", nlp, opts)
        # Keep the IPOPT call in an MX graph for both runtime and C code generation.
        inputs = [casadi.MX.sym(f"p{i}", *s.shape) for i, s in enumerate(params)]
        lbx = casadi.MX.sym("lbx", len(indices))
        ubx = casadi.MX.sym("ubx", len(indices))
        res = solver(
            x0=inputs[-1][indices],
            p=casadi.vertcat(*(casadi.vec(s) for s in inputs)),
            lbx=lbx,
            ubx=ubx,
        )
        return casadi.Function(f"ik_{'_'.join(group)}", [*inputs, lbx, ubx], [res["x"]])

    def export_so(
        self,
        *,
        output_dir: str | Path | None = None,
        conda_prefix: str | Path | None = None,
    ) -> dict[tuple[str, ...], Path]:
        """Compile CasADi group solvers to config-hashed shared libraries using subprocess."""
        if self.ik_config.backend != "casadi":
            raise RuntimeError("export_so is only applicable when PositionIKConfig(backend='casadi')")
        import casadi

        cache_dir = self._cache_dir() if output_dir is None else Path(output_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        casadi_dir = Path(casadi.__file__).resolve().parent
        prefix = Path(conda_prefix) if conda_prefix is not None else (
            Path(os.environ["CONDA_PREFIX"]) if "CONDA_PREFIX" in os.environ else None
        )

        exported: dict[tuple[str, ...], Path] = {}
        for group, func in self._casadi_solvers.items():
            so_path = cache_dir / self._so_path_for_group(group).name
            c_path = so_path.with_suffix(".c")

            cg = casadi.CodeGenerator(c_path.name)
            cg.add(func)
            cg.generate(str(cache_dir) + os.sep)

            cmd = [
                "gcc",
                "-fPIC",
                "-shared",
                "-O3",
                str(c_path),
                "-Dcasadi_inf=INFINITY",
                "-o",
                str(so_path),
                f"-I{casadi_dir / 'include'}",
                f"-L{casadi_dir}",
            ]
            rpaths = [str(casadi_dir)]
            if prefix is not None:
                cmd.extend([f"-I{prefix / 'include'}", f"-L{prefix / 'lib'}"])
                rpaths.append(str(prefix / "lib"))
            cmd.append(f"-Wl,-rpath,{':'.join(rpaths)}")
            cmd.extend(["-lcasadi", "-lipopt", "-lstdc++", "-lm"])

            logger.info("Compiling CasADi shared solver: %s", " ".join(cmd))
            subprocess.run(cmd, check=True)
            exported[group] = so_path
        return exported

    def _solve_group_casadi(
        self,
        group: tuple[str, ...],
        group_targets: Mapping[str, Pose],
        q_base: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        pos_tol: float,
        ori_tol: float,
    ) -> tuple[np.ndarray, int, bool, dict[str, float], dict[str, float], str]:
        q_indices, v_indices = self._group_joint_indices(group)
        func = self._casadi_solvers[group]
        args: list[Any] = []
        for name in group:
            pose = group_targets[name]
            args.extend((pose.position, pose.rotation))
        args.extend((q_base, low[q_indices], high[q_indices]))

        try:
            sol_sub = np.asarray(func(*args), dtype=float).reshape(-1)
        except Exception as exc:
            return q_base.copy(), 1, False, {}, {}, f"CasADi solve failed: {exc}"

        if sol_sub.shape != q_indices.shape or not np.isfinite(sol_sub).all():
            return q_base.copy(), 1, False, {}, {}, "CasADi returned invalid solution"

        q_out = q_base.copy()
        q_out[q_indices] = np.clip(sol_sub, low[q_indices], high[q_indices])
        data = self.kinematics.get_data()
        _, _, pos_errs, ori_errs, _ = self._eval_group_errors(
            q_out, group_targets, data, compute_jacobians=False, v_indices=v_indices
        )
        ok = (
            (self.ik_config.pos_weight == 0.0 or max(pos_errs.values()) < pos_tol)
            and (self.ik_config.ori_weight == 0.0 or max(ori_errs.values()) < ori_tol)
        )
        msg = "converged" if ok else "CasADi solution did not meet tolerance"
        return q_out, 1, ok, pos_errs, ori_errs, msg
