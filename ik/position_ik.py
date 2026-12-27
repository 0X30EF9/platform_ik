"""General-purpose multi-chain position IK with fast analytic LM and optional CasADi backend."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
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

from .config import PositionIKConfig, RobotConfig
from .kinematics import RobotKinematics
from .types import IKCandidate, IKResult, Pose


logger = logging.getLogger(__name__)

_GroupCandidate = tuple[np.ndarray, dict[str, float], dict[str, float], float]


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

        if self.ik_config.backend == "casadi":
            start = time.perf_counter()
            self._init_casadi_backends()
            self.init_time_s = time.perf_counter() - start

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
        raw = self.solve(comp_targets, q_init=q_init_actual, **kwargs)
        q_cmd = calibration.actual_to_command_q(raw.q, self.kinematics)
        candidates = tuple(
            IKCandidate(
                q=calibration.actual_to_command_q(c.q, self.kinematics),
                joint_positions=self.kinematics.q_to_dict(
                    calibration.actual_to_command_q(c.q, self.kinematics)
                ),
                position_errors=dict(c.position_errors),
                orientation_errors=dict(c.orientation_errors),
                min_limit_margin=c.min_limit_margin,
                max_joint_delta=c.max_joint_delta,
            )
            for c in raw.candidates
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
            min_limit_margin=raw.min_limit_margin,
            candidates=candidates,
        )
        self.last_result = result
        return result

    def get_ee_q(self, q: Sequence[float] | np.ndarray, ee_name: str) -> np.ndarray:
        return self.kinematics.get_ee_q(q, ee_name)

    def _wrapped_mask(self) -> np.ndarray:
        kin = self.kinematics
        mask = kin.continuous_mask.copy()
        if self.ik_config.wrap_full_turn_joints:
            mask |= kin.revolute_mask & (kin.upper_limits - kin.lower_limits >= math.tau - 1e-6)
        return mask

    def _wrap_angles_for_limits(
        self, q: np.ndarray, mask: np.ndarray, q_anchor: np.ndarray, step_cap: float | None,
    ) -> np.ndarray:
        """Choose equivalent output angles without introducing a jump in a capped solve."""
        if step_cap is not None or not mask.any():
            return q
        kin = self.kinematics
        q = np.array(q, dtype=float, copy=True)
        for j in np.flatnonzero(mask):
            if kin.continuous_mask[j]:
                q[j] = (q[j] + math.pi) % math.tau - math.pi
                continue
            lo, hi = kin.lower_limits[j], kin.upper_limits[j]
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
        max_restarts: int | None = None,
        diversity: bool = False,
        max_candidates: int = 8,
        validator: Callable[[np.ndarray], bool] | None = None,
        timeout_s: float | None = None,
        rng_seed: int | None = 42,
    ) -> IKResult:
        """Solve position IK for one or more configured end-effectors.

        When ``diversity=True`` (or when ``validator`` rejects the fast primary solution),
        redundant chains automatically sample multiple multi-start + SVD nullspace
        branches so callers (e.g. MoveIt / FCL collision checkers) can pick a valid
        collision-free posture without falling back to slower solvers.

        With ``max_step_rad``, all attempts stay within the initial joint box.
        On a miss, LM can pull toward the initial posture and polish even when
        ``max_restarts=0``. Set ``proximal_fallback=False`` to skip these stages.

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
        deadline = None if timeout_s is None else t0 + float(timeout_s)
        target_poses = self._normalize_targets(targets)
        # Preserve unwrapped inputs from previous capped solves. Only physical
        # limits contribute to reported margins, independently of the step box.
        wrapped = self._wrapped_mask()
        limit_low = self.kinematics.lower_limits.copy()
        limit_high = self.kinematics.upper_limits.copy()
        limit_low[wrapped], limit_high[wrapped] = -math.inf, math.inf
        q_start = self._prepare_q_init(q_init, limit_low, limit_high)

        cfg = self.ik_config
        max_iter = cfg.max_iterations if max_iterations is None else int(max_iterations)
        pos_tol = cfg.pos_tolerance if pos_tolerance is None else float(pos_tolerance)
        ori_tol = cfg.ori_tolerance if ori_tolerance is None else float(ori_tolerance)
        step_cap = cfg.max_step_rad if max_step_rad is None else float(max_step_rad)
        restarts = cfg.max_restarts if max_restarts is None else int(max_restarts)
        max_cands = max(1, min(16, int(max_candidates)))

        low, high = limit_low, limit_high
        if step_cap is not None:
            low = np.maximum(low, q_start - step_cap)
            high = np.minimum(high, q_start + step_cap)
            # Round only outward errors inward. nextafter cannot cross q_start.
            np.nextafter(low, q_start, out=low, where=q_start - low > step_cap)
            np.nextafter(high, q_start, out=high, where=high - q_start > step_cap)

        def _make_candidate(
            q_vec: np.ndarray,
            pe: Mapping[str, float],
            oe: Mapping[str, float],
            active_idx: np.ndarray,
        ) -> IKCandidate:
            margin = self._limit_margin(q_vec, active_idx, limit_low, limit_high)
            return IKCandidate(
                q=q_vec.copy(),
                joint_positions=self.kinematics.q_to_dict(q_vec),
                position_errors=dict(pe),
                orientation_errors=dict(oe),
                min_limit_margin=margin,
                max_joint_delta=float(np.max(np.abs(q_vec - q_start))) if q_vec.size else 0.0,
            )

        active_groups: list[tuple[tuple[str, ...], dict[str, Pose], np.ndarray]] = []
        for group in self.kinematics.ee_groups:
            group_targets = {name: target_poses[name] for name in group if name in target_poses}
            if group_targets:
                q_idx, _ = self._group_joint_indices(tuple(group_targets))
                active_groups.append((group, group_targets, q_idx))
        active_arr = np.concatenate([idx for _, _, idx in active_groups])

        q_sol = self._wrap_angles_for_limits(q_start.copy(), wrapped, q_start, step_cap)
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
                # Partial coupled groups use LM with just the requested targets.
                if cfg.backend == "casadi" and not sample and len(group_targets) == len(group):
                    # Keep the finite scalar model limits for the native solver.
                    lb = self.kinematics.lower_limits if step_cap is None else low
                    ub = self.kinematics.upper_limits if step_cap is None else high
                    g_q, g_iters, g_ok, g_pos, g_ori, g_msg = self._solve_group_casadi(
                        group, group_targets, q_sol, lb, ub, pos_tol, ori_tol
                    )
                    g_q = self._wrap_angles_for_limits(g_q, wrapped, q_start, step_cap)
                    margin = self._limit_margin(g_q, q_idx, low, high)
                    g_cands = [(g_q, g_pos, g_ori, margin)] if g_ok else []
                else:
                    g_q, g_iters, g_ok, g_pos, g_ori, g_msg, g_cands = self._solve_group_lm(
                        group_targets, q_sol, q_start, low, high,
                        max_iter=max_iter, pos_tol=pos_tol, ori_tol=ori_tol,
                        max_restarts=restarts, diversity=sample, step_cap=step_cap,
                        max_candidates=max(8, max_cands) if validator is not None else max_cands,
                        deadline=deadline, rng_seed=rng_seed,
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
            pos_errors, ori_errors = primary.position_errors.copy(), primary.orientation_errors.copy()
        elif _expired(deadline):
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
            joint_positions=self.kinematics.q_to_dict(q_sol),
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
        q_idx_set: set[int] = set()
        for name in ee_names:
            q_idx_set.update(int(i) for i in self.kinematics.ee_q_indices[name])
        q_indices = np.array(sorted(q_idx_set), dtype=int)
        # Scalar 1-DOF joints have identical ordering in q and v.
        v_indices = np.array(
            [self.kinematics.joint_v_indices[self.kinematics.active_joint_names[i]] for i in q_indices],
            dtype=int,
        )
        return q_indices, v_indices

    def _eval_group_errors(
        self,
        q: np.ndarray,
        group_targets: Mapping[str, Pose],
        data: pin.Data,
        *,
        compute_jacobians: bool,
        v_indices: np.ndarray,
        need_residual: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, float], dict[str, float], float]:
        cfg = self.ik_config
        kin = self.kinematics
        w_p = cfg.pos_weight
        w_r = cfg.ori_weight
        w_p_sqrt = math.sqrt(w_p)
        w_r_sqrt = math.sqrt(w_r)
        build_residual = compute_jacobians or need_residual

        if compute_jacobians:
            pin.computeJointJacobians(kin.model, data, q)
            pin.updateFramePlacements(kin.model, data)
        else:
            pin.framesForwardKinematics(kin.model, data, q)

        base_id = kin.base_frame_id
        base_inv = None if base_id == 0 else data.oMf[base_id].inverse()

        if len(group_targets) == 1 and not compute_jacobians and not build_residual:
            (name, target), = group_targets.items()
            ee_pose = data.oMf[kin.ee_frame_ids[name]]
            cur = ee_pose if base_inv is None else base_inv * ee_pose
            e_p = target.position - cur.translation
            e_r = pin.log3(target.rotation @ cur.rotation.T)
            p2 = float(e_p[0] * e_p[0] + e_p[1] * e_p[1] + e_p[2] * e_p[2])
            r2 = float(e_r[0] * e_r[0] + e_r[1] * e_r[1] + e_r[2] * e_r[2])
            return (
                np.empty(0, dtype=float),
                None,
                {name: math.sqrt(p2)},
                {name: math.sqrt(r2)},
                w_p * p2 + w_r * r2,
            )

        residuals: list[np.ndarray] = []
        jac_blocks: list[np.ndarray] = []
        pos_errs: dict[str, float] = {}
        ori_errs: dict[str, float] = {}
        task_cost = 0.0

        for name, target in group_targets.items():
            ee_id = kin.ee_frame_ids[name]
            ee_pose = data.oMf[ee_id]
            cur = ee_pose if base_inv is None else base_inv * ee_pose
            e_p = target.position - cur.translation
            # Geodesic rotation vector in base_frame: R_target = exp([e_r]_x) @ R_cur
            r_err = target.rotation @ cur.rotation.T
            e_r = pin.log3(r_err)

            p2 = float(e_p[0] * e_p[0] + e_p[1] * e_p[1] + e_p[2] * e_p[2])
            r2 = float(e_r[0] * e_r[0] + e_r[1] * e_r[1] + e_r[2] * e_r[2])
            pos_errs[name] = math.sqrt(p2)
            ori_errs[name] = math.sqrt(r2)
            task_cost += w_p * p2 + w_r * r2

            if build_residual:
                if w_p > 0.0:
                    residuals.append(w_p_sqrt * e_p)
                if w_r > 0.0:
                    residuals.append(w_r_sqrt * e_r)

            if compute_jacobians:
                jac = kin._relative_jacobian(
                    kin.model, data, base_id, ee_id, v_indices,
                    base_is_moving=kin._base_is_moving,
                )
                if w_p > 0.0:
                    jac_blocks.append(w_p_sqrt * jac[:3])
                if w_r > 0.0:
                    # R_err changes by a right perturbation -omega_base. J = -de/dq.
                    jac_blocks.append(w_r_sqrt * (pin.Jlog3(r_err) @ jac[3:]))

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
    ) -> float:
        if q_indices.size == 0:
            return 0.0
        q_sub = q[q_indices]
        lo, hi = low[q_indices], high[q_indices]
        finite = np.isfinite(lo) & np.isfinite(hi)
        return float(np.min(np.minimum(q_sub - lo, hi - q_sub), where=finite, initial=math.inf))

    def _limit_repulsion_gradient(
        self,
        q_sub: np.ndarray,
        low_sub: np.ndarray,
        high_sub: np.ndarray,
    ) -> np.ndarray:
        zone = self.ik_config.limit_repulsion_zone_rad
        if zone <= 0.0:
            return np.zeros_like(q_sub)
        d_lo = np.maximum(q_sub - low_sub, 1e-4)
        d_hi = np.maximum(high_sub - q_sub, 1e-4)
        rep = np.zeros_like(q_sub)
        finite = np.isfinite(low_sub) & np.isfinite(high_sub)
        mask_lo = finite & (d_lo < zone)
        mask_hi = finite & (d_hi < zone)
        rep[mask_lo] += (zone - d_lo[mask_lo]) / np.maximum(d_lo[mask_lo], 0.03)
        rep[mask_hi] -= (zone - d_hi[mask_hi]) / np.maximum(d_hi[mask_hi], 0.03)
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
    ) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
        cfg = self.ik_config
        data = self.kinematics.get_data()
        q = q_start.copy()
        n = len(q_indices)
        eye_n = np.eye(n, dtype=float)
        low_sub = low[q_indices]
        high_sub = high[q_indices]
        finite = np.isfinite(low_sub) & np.isfinite(high_sub)
        midpoint = 0.5 * (low_sub[finite] + high_sub[finite])

        _, _, best_pe, best_oe, _ = self._eval_group_errors(
            q, group_targets, data, compute_jacobians=False, v_indices=v_indices
        )
        best_q = q.copy()
        best_margin = self._limit_margin(q, q_indices, low, high)

        def _within(pe: dict[str, float], oe: dict[str, float]) -> bool:
            return (cfg.pos_weight == 0.0 or max(pe.values()) < pos_tol) and (
                cfg.ori_weight == 0.0 or max(oe.values()) < ori_tol
            )

        for _ in range(steps):
            if _expired(deadline) or best_margin >= cfg.desired_limit_margin_rad + 0.05:
                break
            r_vec, j_mat, _, _, _ = self._eval_group_errors(
                q, group_targets, data, compute_jacobians=True, v_indices=v_indices
            )
            assert j_mat is not None
            if n <= j_mat.shape[0]:
                break
            jt_j = j_mat.T @ j_mat + 1e-5 * eye_n
            try:
                dq_corr = np.linalg.solve(jt_j, j_mat.T @ r_vec)
                null_proj = eye_n - np.linalg.solve(jt_j, j_mat.T @ j_mat)
            except np.linalg.LinAlgError:
                break
            q_sub = q[q_indices]
            sec = 0.25 * self._limit_repulsion_gradient(q_sub, low_sub, high_sub)
            sec[finite] += 0.04 * (midpoint - q_sub[finite])
            dq_null = null_proj @ sec
            n_norm = float(np.linalg.norm(dq_null))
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
                    q_try, group_targets, data, compute_jacobians=True, v_indices=v_indices
                )
                if _expired(deadline):
                    break
                assert j_c is not None
                try:
                    dq_snap = np.linalg.solve(j_c.T @ j_c + 1e-6 * eye_n, j_c.T @ r_c)
                    q_try[q_indices] = np.clip(q_try[q_indices] + dq_snap, low_sub, high_sub)
                except np.linalg.LinAlgError:
                    pass
                _, _, pe_c, oe_c, _ = self._eval_group_errors(
                    q_try, group_targets, data, compute_jacobians=False, v_indices=v_indices
                )
                m_try = self._limit_margin(q_try, q_indices, low, high)
                if _within(pe_c, oe_c) and m_try > best_margin + 1e-4:
                    q = q_try
                    best_q, best_pe, best_oe, best_margin = q_try.copy(), pe_c, oe_c, m_try
                    improved = True
                    break
            if not improved:
                break
        return best_q, best_pe, best_oe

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
    ) -> list[_GroupCandidate]:
        """Walk along the exact SVD nullspace manifold at constant target pose."""
        cfg = self.ik_config
        data = self.kinematics.get_data()
        n = len(q_indices)
        low_sub = low[q_indices]
        high_sub = high[q_indices]
        eye_n = np.eye(n, dtype=float)
        samples: list[_GroupCandidate] = []

        _, j0, _, _, _ = self._eval_group_errors(
            q_base, group_targets, data, compute_jacobians=True, v_indices=v_indices
        )
        assert j0 is not None
        null_dim = n - j0.shape[0]
        if null_dim <= 0:
            return samples
        try:
            _, _, vt0 = np.linalg.svd(j0, full_matrices=True)
        except np.linalg.LinAlgError:
            return samples

        def _within(pe: dict[str, float], oe: dict[str, float]) -> bool:
            return (cfg.pos_weight == 0.0 or max(pe.values()) < pos_tol) and (
                cfg.ori_weight == 0.0 or max(oe.values()) < ori_tol
            )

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
                    q_try[q_indices] = np.clip(q_curr[q_indices] + step_rad * v_prev, low_sub, high_sub)
                    if float(np.linalg.norm(q_try[q_indices] - q_curr[q_indices])) < 1e-4:
                        break
                    snapped = False
                    pe_c: dict[str, float] = {}
                    oe_c: dict[str, float] = {}
                    for _ in range(3):
                        if _expired(deadline):
                            return samples
                        r_c, j_c, pe_c, oe_c, _ = self._eval_group_errors(
                            q_try, group_targets, data, compute_jacobians=True, v_indices=v_indices
                        )
                        assert j_c is not None
                        if _within(pe_c, oe_c):
                            snapped = True
                            break
                        try:
                            dq_snap = np.linalg.solve(j_c.T @ j_c + 1e-5 * eye_n, j_c.T @ r_c)
                        except np.linalg.LinAlgError:
                            break
                        q_try[q_indices] = np.clip(q_try[q_indices] + dq_snap, low_sub, high_sub)
                    if _expired(deadline):
                        return samples
                    if not snapped:
                        _, _, pe_c, oe_c, _ = self._eval_group_errors(
                            q_try, group_targets, data, compute_jacobians=False, v_indices=v_indices
                        )
                        snapped = _within(pe_c, oe_c)
                    if not snapped or float(np.max(np.abs(q_try[q_indices] - q_curr[q_indices]))) < 0.02:
                        break
                    q_curr = q_try
                    samples.append(
                        (q_curr.copy(), pe_c, oe_c, self._limit_margin(q_curr, q_indices, low, high))
                    )
                    _, j_n, _, _, _ = self._eval_group_errors(
                        q_curr, group_targets, data, compute_jacobians=True, v_indices=v_indices
                    )
                    assert j_n is not None
                    try:
                        _, _, vt_n = np.linalg.svd(j_n, full_matrices=True)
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
    ) -> tuple[np.ndarray, int, bool, dict[str, float], dict[str, float], float]:
        """Minimize the regularized objective, returning only the task cost for ranking."""
        cfg = self.ik_config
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

        lam = cfg.damping_init if damping_init is None else damping_init
        r_vec, j_mat, pos_errs, ori_errs, task_cost = self._eval_group_errors(
            q, group_targets, data, compute_jacobians=True, v_indices=v_indices
        )
        assert j_mat is not None

        def _within_tol(pe: dict[str, float], oe: dict[str, float]) -> bool:
            p_ok = cfg.pos_weight == 0.0 or max(pe.values()) < pos_tol
            o_ok = cfg.ori_weight == 0.0 or max(oe.values()) < ori_tol
            return p_ok and o_ok

        initial_ok = _within_tol(pos_errs, ori_errs)
        if initial_ok or not n:
            return q, 0, initial_ok, pos_errs, ori_errs, task_cost

        eye_n = np.eye(n, dtype=float)
        damping = eye_n if mode == "fixed" else np.zeros((n, n), dtype=float)
        use_nullspace = proximal_weight == 0.0 and n > j_mat.shape[0] and (
            cfg.posture_weight > 0.0 or cfg.smooth_weight > 0.0 or cfg.limit_repulsion_weight > 0.0
        )
        null_scales = (1.0, 0.0) if mode == "fixed" else (1.0, 0.5, 0.0)
        win_cost = task_cost
        iters = 0
        for iters in range(1, max_iter + 1):
            if _expired(deadline):
                break
            q_sub = q[q_indices]
            jt_j = j_mat.T @ j_mat
            jt_r = j_mat.T @ r_vec
            # The pull toward the anchor must not affect the damping scale.
            if mode != "fixed":
                diag_task = jt_j.diagonal()
                max_diag = max(1.0, float(diag_task.max()))
                if mode == "relative":
                    damping.flat[:: n + 1] = max_diag
                else:
                    damping.flat[:: n + 1] = np.maximum(diag_task, 1e-6 * max_diag)

            cost = task_cost
            sec_grad = None
            if proximal_weight > 0.0:
                anchor_delta = q_anc_sub - q_sub
                cost += proximal_weight * float(anchor_delta @ anchor_delta)
                jt_j.flat[:: n + 1] += proximal_weight
                jt_r += proximal_weight * anchor_delta
            elif use_nullspace:
                sec_grad = (
                    cfg.posture_weight * (q_nom_sub - q_sub)
                    + cfg.smooth_weight * (q_anc_sub - q_sub)
                    + cfg.limit_repulsion_weight * self._limit_repulsion_gradient(q_sub, low_sub, high_sub)
                )

            accepted = False
            while lam <= cfg.damping_max and not _expired(deadline):
                h_mat = jt_j + lam * damping
                null_step = None
                ns_full = None
                try:
                    if sec_grad is not None:
                        rhs = np.empty((n, 2), dtype=float)
                        rhs[:, 0] = jt_r
                        rhs[:, 1] = jt_j @ sec_grad
                        sol = np.linalg.solve(h_mat, rhs)
                        dq_task = sol[:, 0]
                        ns_full = sec_grad - sol[:, 1]
                    else:
                        dq_task = np.linalg.solve(h_mat, jt_r)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue

                # Active-set re-solve when variables are pinned against bounds and pushing outward.
                blocked = ((q_sub <= low_sub + 1e-9) & (dq_task < 0.0)) | (
                    (q_sub >= high_sub - 1e-9) & (dq_task > 0.0)
                )
                if np.any(blocked):
                    if np.all(blocked):
                        break
                    free = ~blocked
                    h_free = h_mat[free][:, free]
                    jt_j_free = jt_j[free][:, free]
                    jr_free = jt_r[free]
                    try:
                        dq_free = np.linalg.solve(h_free, jr_free)
                        if mode != "fixed" and proximal_weight == 0.0:
                            # Refine the free step once to reduce damping bias at a pinned joint.
                            dq_free += np.linalg.solve(h_free, jr_free - jt_j_free @ dq_free)
                        dq_task = np.zeros(n, dtype=float)
                        dq_task[free] = dq_free
                        if sec_grad is not None:
                            sec_free = sec_grad[free]
                            null_step = np.zeros(n, dtype=float)
                            null_step[free] = sec_free - np.linalg.solve(h_free, jt_j_free @ sec_free)
                    except np.linalg.LinAlgError:
                        lam *= 10.0
                        continue
                else:
                    null_step = ns_full

                if null_step is not None:
                    step_norm = math.sqrt(float(null_step @ null_step))
                    if step_norm > 0.2:
                        null_step *= 0.2 / step_norm

                # Backtrack the secondary motion before abandoning it for a task-only trial.
                scales = null_scales if null_step is not None else (0.0,)
                for alpha in scales:
                    if _expired(deadline):
                        return q, iters, False, pos_errs, ori_errs, task_cost
                    dq = dq_task
                    if alpha and null_step is not None:
                        dq = dq_task + alpha * null_step
                    dn = float(np.max(np.abs(dq))) if step is not None else 0.0
                    step_capped = dn > delta
                    if step_capped:
                        dq = dq * (delta / dn)
                    trial_sub = np.clip(q_sub + dq, low_sub, high_sub)
                    dq_eff = trial_sub - q_sub
                    if not alpha and float(dq_eff @ dq_eff) < 1e-24:
                        return q, iters, False, pos_errs, ori_errs, task_cost
                    q_trial = q.copy()
                    q_trial[q_indices] = trial_sub
                    _, _, pe_t, oe_t, task_t = self._eval_group_errors(
                        q_trial,
                        group_targets,
                        data,
                        compute_jacobians=False,
                        v_indices=v_indices,
                        need_residual=False,
                    )
                    cost_t = task_t
                    if proximal_weight > 0.0:
                        anchor_delta = q_anc_sub - trial_sub
                        cost_t += proximal_weight * float(anchor_delta @ anchor_delta)
                    if cost_t < cost or (
                        alpha and _within_tol(pe_t, oe_t)
                        and cost_t <= cost * 1.05 + 1e-12
                        and self._limit_margin(q_trial, q_indices, low, high)
                        > self._limit_margin(q, q_indices, low, high)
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
                    and self._limit_margin(q, q_indices, low, high) < cfg.desired_limit_margin_rad
                ):
                    q, pos_errs, ori_errs = self._polish_limit_margin(
                        q,
                        group_targets,
                        q_indices,
                        v_indices,
                        low,
                        high,
                        pos_tol=pos_tol,
                        ori_tol=ori_tol,
                        deadline=deadline,
                    )
                    task_cost = sum(
                        cfg.pos_weight * pos_errs[k] ** 2 + cfg.ori_weight * ori_errs[k] ** 2
                        for k in group_targets
                    )
                return q, iters, True, pos_errs, ori_errs, task_cost

            if (
                stagnation_window is not None
                and proximal_weight == 0.0
                and iters % stagnation_window == 0
            ):
                far_from_tol = (
                    (cfg.pos_weight > 0.0 and max(pos_errs.values()) > 5.0 * pos_tol)
                    or (cfg.ori_weight > 0.0 and max(ori_errs.values()) > 5.0 * ori_tol)
                )
                if far_from_tol and task_cost > stagnation_ratio * win_cost:
                    break
                win_cost = task_cost

            if iters == max_iter:
                break
            r_vec, j_mat, pos_errs, ori_errs, task_cost = self._eval_group_errors(
                q, group_targets, data, compute_jacobians=True, v_indices=v_indices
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
        max_candidates: int = 8,
        deadline: float | None = None,
        rng_seed: int | None = 42,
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

        cfg = self.ik_config
        kin = self.kinematics
        wrapped = self._wrapped_mask()
        check_gap = step_cap is None and cfg.wrap_full_turn_joints and np.any(
            wrapped & (kin.upper_limits - kin.lower_limits < math.tau)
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
                lo[unbounded] = np.where(kin.continuous_mask[idx], -math.pi, kin.lower_limits[idx])
                hi[unbounded] = np.where(kin.continuous_mask[idx], math.pi, kin.upper_limits[idx])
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
            q_cand = self._wrap_angles_for_limits(q, wrapped, q_anchor, step_cap)
            if check_gap and not np.array_equal(q_cand, q):
                # Clamping a rounded full-turn limit can matter at tight tolerances.
                _, _, pe, oe, cost = self._eval_group_errors(
                    q_cand, group_targets, kin.get_data(), compute_jacobians=False, v_indices=v_indices
                )
                ok = (cfg.pos_weight == 0.0 or max(pe.values()) < pos_tol) and (
                    cfg.ori_weight == 0.0 or max(oe.values()) < ori_tol
                )
            if cost < best_cost:
                best_q, best_pos, best_ori, best_cost = q_cand, pe, oe, cost
            if ok:
                if margin is None:
                    margin = self._limit_margin(q_cand, q_indices, low, high)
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
                if float(np.max(np.abs(cq[q_indices] - sweep_bases[0][q_indices]))) >= 0.35:
                    sweep_bases.append(cq)
                    break
            for base_q in sweep_bases:
                if _expired(deadline):
                    break
                branches = self._sample_nullspace_branches(
                    base_q, group_targets, q_indices, v_indices, low, high,
                    pos_tol=pos_tol, ori_tol=ori_tol, deadline=deadline,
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
                delta = float(np.sum(np.abs(cq[q_indices] - q_anchor[q_indices])))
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
                    float(np.max(np.abs(cq[q_indices] - ex[0][q_indices]))) >= 0.12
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
