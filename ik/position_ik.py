"""General-purpose multi-chain position IK with fast analytic LM and optional CasADi backend."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import logging
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import pinocchio as pin

from .config import PositionIKConfig, RobotConfig
from .kinematics import RobotKinematics
from .types import IKCandidate, IKResult, Pose


logger = logging.getLogger(__name__)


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

    def get_ee_q(self, q: Sequence[float] | np.ndarray, ee_name: str) -> np.ndarray:
        return self.kinematics.get_ee_q(q, ee_name)

    def _prepare_q_init(
        self,
        q_init: Sequence[float] | np.ndarray | Mapping[str, float] | None,
    ) -> np.ndarray:
        if q_init is None:
            return self.kinematics.nominal_q.copy()
        if isinstance(q_init, Mapping):
            return self.kinematics.q_from_dict(q_init, require_all=False, limit_tolerance=1e-2)
        arr = np.asarray(q_init, dtype=float).reshape(-1)
        if arr.shape != (self.nq,) or not np.isfinite(arr).all():
            raise ValueError(f"q_init must be a finite vector of length {self.nq}")
        return np.clip(arr, self.kinematics.lower_limits, self.kinematics.upper_limits)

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
    ) -> IKResult:
        """Solve position IK for one or more configured end-effectors.

        When ``diversity=True`` (or when ``validator`` rejects the fast primary solution),
        redundant chains automatically sample multiple multi-start + SVD nullspace
        branches so callers (e.g. MoveIt / FCL collision checkers) can pick a valid
        collision-free posture without falling back to slower solvers.

        Never silently swallows invalid inputs (raises ValueError); returns an
        ``IKResult`` with ``success=False`` if tolerances or ``validator`` are not met.
        """
        t0 = time.perf_counter()
        target_poses = self._normalize_targets(targets)
        q_start = self._prepare_q_init(q_init)

        cfg = self.ik_config
        max_iter = cfg.max_iterations if max_iterations is None else int(max_iterations)
        pos_tol = cfg.pos_tolerance if pos_tolerance is None else float(pos_tolerance)
        ori_tol = cfg.ori_tolerance if ori_tolerance is None else float(ori_tolerance)
        step_cap = cfg.max_step_rad if max_step_rad is None else float(max_step_rad)
        restarts = cfg.max_restarts if max_restarts is None else int(max_restarts)
        max_cands = max(1, min(16, int(max_candidates)))
        if step_cap is not None:
            restarts = 0

        low = self.kinematics.lower_limits.copy()
        high = self.kinematics.upper_limits.copy()
        if step_cap is not None:
            low = np.maximum(low, q_start - step_cap)
            high = np.minimum(high, q_start + step_cap)

        def _make_candidate(
            q_vec: np.ndarray,
            pe: Mapping[str, float],
            oe: Mapping[str, float],
            active_idx: np.ndarray,
        ) -> IKCandidate:
            margin = self._limit_margin(q_vec, active_idx, self.kinematics.lower_limits, self.kinematics.upper_limits)
            return IKCandidate(
                q=q_vec.copy(),
                joint_positions=self.kinematics.q_to_dict(q_vec),
                position_errors=dict(pe),
                orientation_errors=dict(oe),
                min_limit_margin=margin,
                max_joint_delta=float(np.max(np.abs(q_vec - q_start))) if q_vec.size else 0.0,
            )

        q_sol = q_start.copy()
        total_iters = 0
        pos_errors: dict[str, float] = {}
        ori_errors: dict[str, float] = {}
        all_converged = True
        messages: list[str] = []
        active_indices_all: list[int] = []
        group_candidate_lists: list[tuple[np.ndarray, list[tuple[np.ndarray, dict[str, float], dict[str, float], float]]]] = []

        # Solve each independent kinematic group separately.
        for group in self.kinematics.ee_groups:
            group_targets = {name: target_poses[name] for name in group if name in target_poses}
            if not group_targets:
                continue
            q_idx, _ = self._group_joint_indices(tuple(group_targets.keys()))
            active_indices_all.extend(int(i) for i in q_idx)

            if cfg.backend == "casadi" and not diversity:
                g_q, g_iters, g_ok, g_pos, g_ori, g_msg = self._solve_group_casadi(
                    group, group_targets, q_sol, low, high, pos_tol, ori_tol
                )
                g_cands = [(g_q, g_pos, g_ori, self._limit_margin(g_q, q_idx, self.kinematics.lower_limits, self.kinematics.upper_limits))] if g_ok else []
            else:
                g_q, g_iters, g_ok, g_pos, g_ori, g_msg, g_cands = self._solve_group_lm(
                    group_targets,
                    q_sol,
                    q_start,
                    low,
                    high,
                    max_iter=max_iter,
                    pos_tol=pos_tol,
                    ori_tol=ori_tol,
                    max_restarts=restarts,
                    diversity=diversity,
                    max_candidates=max_cands,
                )

            # Auto-escalate to diverse SVD nullspace sampling if a validator rejects the fast primary solution.
            if g_ok and validator is not None and not diversity:
                q_probe = q_sol.copy()
                q_probe[q_idx] = g_q[q_idx]
                if not bool(validator(q_probe)):
                    (
                        d_q,
                        d_iters,
                        d_ok,
                        d_pos,
                        d_ori,
                        d_msg,
                        d_cands,
                    ) = self._solve_group_lm(
                        group_targets,
                        q_sol,
                        q_start,
                        low,
                        high,
                        max_iter=max_iter,
                        pos_tol=pos_tol,
                        ori_tol=ori_tol,
                        max_restarts=max(restarts, 6),
                        diversity=True,
                        max_candidates=max(max_cands, 8),
                    )
                    total_iters += d_iters
                    if d_ok and d_cands:
                        g_cands = d_cands
                        g_q, g_pos, g_ori, g_msg = d_q, d_pos, d_ori, d_msg

            if g_ok and validator is not None:
                valid_cands = []
                for cq, cpe, coe, cm in g_cands:
                    q_test = q_sol.copy()
                    q_test[q_idx] = cq[q_idx]
                    if bool(validator(q_test)):
                        valid_cands.append((cq, cpe, coe, cm))
                        if not diversity:
                            break
                if valid_cands:
                    g_cands = valid_cands
                    g_q, g_pos, g_ori, _ = valid_cands[0]
                else:
                    g_ok = False
                    g_cands = []
                    g_msg = "all converged candidates rejected by validator"

            q_sol = g_q
            total_iters += g_iters
            pos_errors.update(g_pos)
            ori_errors.update(g_ori)
            if not g_ok:
                all_converged = False
                messages.append(f"{'+'.join(group_targets)}: {g_msg}")
            else:
                group_candidate_lists.append((q_idx, g_cands))

        active_arr = np.array(sorted(set(active_indices_all)), dtype=int)
        final_candidates: list[IKCandidate] = []
        if all_converged and group_candidate_lists:
            if len(group_candidate_lists) == 1:
                _, single_cands = group_candidate_lists[0]
                for cq, cpe, coe, _ in single_cands[:max_cands]:
                    final_candidates.append(_make_candidate(cq, cpe, coe, active_arr))
            else:
                # Multi-group: include primary combined solution plus per-group variations up to max_cands.
                final_candidates.append(_make_candidate(q_sol, pos_errors, ori_errors, active_arr))
                for g_idx, g_cands in group_candidate_lists:
                    for cq, cpe, coe, _ in g_cands[1:]:
                        if len(final_candidates) >= max_cands:
                            break
                        q_merged = q_sol.copy()
                        q_merged[g_idx] = cq[g_idx]
                        pe_merged = dict(pos_errors)
                        pe_merged.update(cpe)
                        oe_merged = dict(ori_errors)
                        oe_merged.update(coe)
                        final_candidates.append(_make_candidate(q_merged, pe_merged, oe_merged, active_arr))

        min_margin = (
            final_candidates[0].min_limit_margin
            if final_candidates
            else self._limit_margin(q_sol, active_arr, self.kinematics.lower_limits, self.kinematics.upper_limits)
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
            message="converged" if all_converged else "; ".join(messages),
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
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, float], dict[str, float], float]:
        cfg = self.ik_config
        w_p_sqrt = float(np.sqrt(cfg.pos_weight))
        w_r_sqrt = float(np.sqrt(cfg.ori_weight))

        if compute_jacobians:
            pin.computeJointJacobians(self.kinematics.model, data, q)
            pin.updateFramePlacements(self.kinematics.model, data)
        else:
            pin.framesForwardKinematics(self.kinematics.model, data, q)

        base_pose = data.oMf[self.kinematics.base_frame_id]
        base_inv = base_pose.inverse()
        r_base_from_world = base_pose.rotation.T

        residuals: list[np.ndarray] = []
        jac_blocks: list[np.ndarray] = []
        pos_errs: dict[str, float] = {}
        ori_errs: dict[str, float] = {}
        task_cost = 0.0

        for name, target in group_targets.items():
            ee_id = self.kinematics.ee_frame_ids[name]
            cur = base_inv * data.oMf[ee_id]
            e_p = target.position - cur.translation
            # Geodesic rotation vector in base_frame: R_target = exp([e_r]_x) @ R_cur
            e_r = pin.log3(target.rotation @ cur.rotation.T)

            p_norm = float(np.linalg.norm(e_p))
            r_norm = float(np.linalg.norm(e_r))
            pos_errs[name] = p_norm
            ori_errs[name] = r_norm
            task_cost += cfg.pos_weight * (p_norm * p_norm) + cfg.ori_weight * (r_norm * r_norm)

            if cfg.pos_weight > 0.0:
                residuals.append(w_p_sqrt * e_p)
            if cfg.ori_weight > 0.0:
                residuals.append(w_r_sqrt * e_r)

            if compute_jacobians:
                jac_world = np.asarray(
                    pin.getFrameJacobian(
                        self.kinematics.model, data, ee_id, pin.LOCAL_WORLD_ALIGNED
                    ),
                    dtype=float,
                )
                if cfg.pos_weight > 0.0:
                    jac_blocks.append(w_p_sqrt * (r_base_from_world @ jac_world[:3, v_indices]))
                if cfg.ori_weight > 0.0:
                    jac_blocks.append(w_r_sqrt * (r_base_from_world @ jac_world[3:, v_indices]))

        r_vec = np.concatenate(residuals)
        j_mat = np.vstack(jac_blocks) if compute_jacobians else None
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
        return float(np.min(np.minimum(q_sub - low[q_indices], high[q_indices] - q_sub)))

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
        mask_lo = d_lo < zone
        mask_hi = d_hi < zone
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
    ) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
        cfg = self.ik_config
        data = self.kinematics.get_data()
        q = q_start.copy()
        n = len(q_indices)
        eye_n = np.eye(n, dtype=float)
        low_sub = low[q_indices]
        high_sub = high[q_indices]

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
            if best_margin >= cfg.desired_limit_margin_rad + 0.05:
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
            sec = 0.25 * self._limit_repulsion_gradient(q_sub, low_sub, high_sub) + 0.04 * (
                0.5 * (low_sub + high_sub) - q_sub
            )
            dq_null = null_proj @ sec
            n_norm = float(np.linalg.norm(dq_null))
            if n_norm < 1e-5:
                break
            if n_norm > 0.14:
                dq_null *= 0.14 / n_norm

            improved = False
            for alpha in (1.0, 0.5, 0.25):
                q_try = q.copy()
                q_try[q_indices] = np.clip(q_sub + dq_corr + alpha * dq_null, low_sub, high_sub)
                r_c, j_c, _, _, _ = self._eval_group_errors(
                    q_try, group_targets, data, compute_jacobians=True, v_indices=v_indices
                )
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
    ) -> list[tuple[np.ndarray, dict[str, float], dict[str, float], float]]:
        """Walk along the exact SVD nullspace manifold at constant target pose."""
        cfg = self.ik_config
        data = self.kinematics.get_data()
        n = len(q_indices)
        low_sub = low[q_indices]
        high_sub = high[q_indices]
        eye_n = np.eye(n, dtype=float)
        samples: list[tuple[np.ndarray, dict[str, float], dict[str, float], float]] = []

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
                    q_try = q_curr.copy()
                    q_try[q_indices] = np.clip(q_curr[q_indices] + step_rad * v_prev, low_sub, high_sub)
                    if float(np.linalg.norm(q_try[q_indices] - q_curr[q_indices])) < 1e-4:
                        break
                    snapped = False
                    pe_c: dict[str, float] = {}
                    oe_c: dict[str, float] = {}
                    for _ in range(3):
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
    ) -> tuple[np.ndarray, int, bool, dict[str, float], dict[str, float], float]:
        cfg = self.ik_config
        data = self.kinematics.get_data()
        q = q_seed.copy()
        q_nom_sub = self.kinematics.nominal_q[q_indices]
        q_anc_sub = q_anchor[q_indices]
        low_sub = low[q_indices]
        high_sub = high[q_indices]
        n = len(q_indices)

        lam = cfg.damping_init
        r_vec, j_mat, pos_errs, ori_errs, cost = self._eval_group_errors(
            q, group_targets, data, compute_jacobians=True, v_indices=v_indices
        )
        assert j_mat is not None

        def _within_tol(pe: dict[str, float], oe: dict[str, float]) -> bool:
            p_ok = cfg.pos_weight == 0.0 or max(pe.values()) < pos_tol
            o_ok = cfg.ori_weight == 0.0 or max(oe.values()) < ori_tol
            return p_ok and o_ok

        if _within_tol(pos_errs, ori_errs):
            return q, 0, True, pos_errs, ori_errs, cost

        eye_n = np.eye(n, dtype=float)
        iters = 0
        for iters in range(1, max_iter + 1):
            jt_j = j_mat.T @ j_mat
            jt_r = j_mat.T @ r_vec

            # Secondary posture + smoothness + limit-repulsion step projected into the task nullspace
            # so redundant DOFs stay comfortable and away from bounds without biasing pose accuracy.
            sec_grad = (
                cfg.posture_weight * (q_nom_sub - q[q_indices])
                + cfg.smooth_weight * (q_anc_sub - q[q_indices])
                + cfg.limit_repulsion_weight * self._limit_repulsion_gradient(q[q_indices], low_sub, high_sub)
            )

            accepted = False
            while lam <= cfg.damping_max:
                h_mat = jt_j + lam * eye_n
                try:
                    dq_task = np.linalg.solve(h_mat, jt_r)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue

                # Active-set re-solve when variables are pinned against bounds and pushing outward.
                q_sub = q[q_indices]
                blocked = ((q_sub <= low_sub + 1e-9) & (dq_task < 0.0)) | (
                    (q_sub >= high_sub - 1e-9) & (dq_task > 0.0)
                )
                if np.any(blocked) and not np.all(blocked):
                    free = ~blocked
                    h_free = h_mat[np.ix_(free, free)]
                    try:
                        dq_free = np.linalg.solve(h_free, jt_r[free])
                        dq_task = np.zeros(n, dtype=float)
                        dq_task[free] = dq_free
                    except np.linalg.LinAlgError:
                        pass

                # Compute nullspace-projected secondary motion (active only for redundant chains).
                dq = dq_task
                if (
                    cfg.posture_weight > 0.0
                    or cfg.smooth_weight > 0.0
                    or cfg.limit_repulsion_weight > 0.0
                ) and n > j_mat.shape[0]:
                    try:
                        j_pinv_j = np.linalg.solve(h_mat, jt_j)
                        null_step = (eye_n - j_pinv_j) @ sec_grad
                        step_norm = float(np.linalg.norm(null_step))
                        if step_norm > 0.2:
                            null_step *= 0.2 / step_norm
                        dq_with_null = dq_task + null_step
                        q_trial = q.copy()
                        q_trial[q_indices] = np.clip(q_sub + dq_with_null, low_sub, high_sub)
                        _, _, pe_t, oe_t, cost_t = self._eval_group_errors(
                            q_trial, group_targets, data, compute_jacobians=False, v_indices=v_indices
                        )
                        if cost_t < cost:
                            q = q_trial
                            cost = cost_t
                            pos_errs, ori_errs = pe_t, oe_t
                            lam = max(cfg.damping_min, lam * 0.35)
                            accepted = True
                            break
                    except np.linalg.LinAlgError:
                        pass

                q_trial = q.copy()
                q_trial[q_indices] = np.clip(q_sub + dq, low_sub, high_sub)
                step_delta = float(np.linalg.norm(q_trial[q_indices] - q_sub))
                if step_delta < 1e-12:
                    break

                _, _, pe_t, oe_t, cost_t = self._eval_group_errors(
                    q_trial, group_targets, data, compute_jacobians=False, v_indices=v_indices
                )
                if cost_t < cost:
                    q = q_trial
                    cost = cost_t
                    pos_errs, ori_errs = pe_t, oe_t
                    lam = max(cfg.damping_min, lam * 0.35)
                    accepted = True
                    break

                lam *= 5.0

            if not accepted:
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
                    )
                return q, iters, True, pos_errs, ori_errs, cost

            r_vec, j_mat, pos_errs, ori_errs, cost = self._eval_group_errors(
                q, group_targets, data, compute_jacobians=True, v_indices=v_indices
            )
            assert j_mat is not None

        return q, iters, _within_tol(pos_errs, ori_errs), pos_errs, ori_errs, cost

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
        max_candidates: int = 8,
    ) -> tuple[
        np.ndarray,
        int,
        bool,
        dict[str, float],
        dict[str, float],
        str,
        list[tuple[np.ndarray, dict[str, float], dict[str, float], float]],
    ]:
        q_indices, v_indices = self._group_joint_indices(tuple(group_targets.keys()))

        effective_restarts = max(max_restarts, 6) if diversity else max_restarts
        seeds: list[np.ndarray] = [q_base.copy()]
        if effective_restarts > 0:
            # Deterministic restart seeds: nominal posture, limit midpoint, then seeded interior samples.
            nom_seed = q_base.copy()
            nom_seed[q_indices] = np.clip(
                self.kinematics.nominal_q[q_indices], low[q_indices], high[q_indices]
            )
            seeds.append(nom_seed)

            mid_seed = q_base.copy()
            mid_seed[q_indices] = 0.5 * (low[q_indices] + high[q_indices])
            seeds.append(mid_seed)

            rng = np.random.default_rng(42)
            span = high[q_indices] - low[q_indices]
            for _ in range(max(0, effective_restarts - 2)):
                rnd = q_base.copy()
                rnd[q_indices] = low[q_indices] + rng.uniform(0.15, 0.85, size=len(q_indices)) * span
                seeds.append(rnd)
            seeds = seeds[: effective_restarts + 1]

        best_q = q_base.copy()
        best_pos: dict[str, float] = {}
        best_ori: dict[str, float] = {}
        best_cost = float("inf")
        total_iters = 0
        converged_raw: list[tuple[np.ndarray, dict[str, float], dict[str, float], float]] = []

        for seed in seeds:
            q_cand, iters, ok, pe, oe, cost = self._run_lm_attempt(
                group_targets,
                seed,
                q_anchor,
                q_indices,
                v_indices,
                low,
                high,
                max_iter=max_iter,
                pos_tol=pos_tol,
                ori_tol=ori_tol,
            )
            total_iters += iters
            if cost < best_cost:
                best_q, best_pos, best_ori, best_cost = q_cand, pe, oe, cost
            if ok:
                margin = self._limit_margin(q_cand, q_indices, low, high)
                converged_raw.append((q_cand, pe, oe, margin))
                if not diversity and margin >= self.ik_config.desired_limit_margin_rad:
                    return q_cand, total_iters, True, pe, oe, "converged", [(q_cand, pe, oe, margin)]

        if diversity and converged_raw:
            sweep_bases = [converged_raw[0][0]]
            for cq, _, _, _ in converged_raw[1:]:
                if float(np.max(np.abs(cq[q_indices] - sweep_bases[0][q_indices]))) >= 0.35:
                    sweep_bases.append(cq)
                    break
            for base_q in sweep_bases:
                converged_raw.extend(
                    self._sample_nullspace_branches(
                        base_q,
                        group_targets,
                        q_indices,
                        v_indices,
                        low,
                        high,
                        pos_tol=pos_tol,
                        ori_tol=ori_tol,
                    )
                )

        if converged_raw:
            desired = self.ik_config.desired_limit_margin_rad

            def _rank(item: tuple[np.ndarray, dict[str, float], dict[str, float], float]) -> tuple[int, float, float]:
                cq, _, _, margin = item
                delta = float(np.sum(np.abs(cq[q_indices] - q_anchor[q_indices])))
                if margin >= desired:
                    return (0, delta, -margin)
                if margin >= 0.5 * desired:
                    return (1, -margin, delta)
                return (2, -margin, delta)

            ranked = sorted(converged_raw, key=_rank)
            unique: list[tuple[np.ndarray, dict[str, float], dict[str, float], float]] = []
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
                "converged",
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
        tag = f"{fp}_{'_'.join(group)}_pw{cfg.pos_weight:g}_ow{cfg.ori_weight:g}"
        return self._cache_dir() / f"ik_solver_{tag}.so"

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

        q = casadi.SX.sym("q", nq)
        q_init = casadi.SX.sym("q_init", nq)
        q_nom = casadi.DM(self.kinematics.nominal_q)

        cpin.forwardKinematics(cmodel, cdata, q)
        cpin.updateFramePlacement(cmodel, cdata, self.kinematics.base_frame_id)
        base_inv = cdata.oMf[self.kinematics.base_frame_id].inverse()

        target_syms: list[Any] = []
        param_parts: list[Any] = []
        cost = (
            cfg.posture_weight * casadi.sumsqr(q - q_nom)
            + cfg.smooth_weight * casadi.sumsqr(q - q_init)
        )

        for name in group:
            ee_id = self.kinematics.ee_frame_ids[name]
            cpin.updateFramePlacement(cmodel, cdata, ee_id)
            t_pos = casadi.SX.sym(f"{name}_pos", 3)
            t_rot = casadi.SX.sym(f"{name}_rot", 3, 3)
            target_syms.extend((t_pos, t_rot))
            param_parts.extend((t_pos, casadi.vec(t_rot)))

            cur = base_inv * cdata.oMf[ee_id]
            e_p = cur.translation - t_pos
            # Smooth Frobenius rotation error on SO(3): 0.5 * ||R - R_t||_F^2 (no log3 singularity at pi).
            e_r_frob = cur.rotation - t_rot
            cost += cfg.pos_weight * casadi.sumsqr(e_p) + 0.5 * cfg.ori_weight * casadi.sumsqr(e_r_frob)

        param_parts.append(q_init)
        p_vec = casadi.vertcat(*param_parts)
        nlp = {"x": q, "f": cost, "p": p_vec}

        opts: dict[str, Any] = {
            "ipopt": {
                "print_level": 0,
                "max_iter": min(cfg.max_iterations, 60),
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
        res = solver(
            x0=q_init,
            p=p_vec,
            lbx=self.kinematics.lower_limits,
            ubx=self.kinematics.upper_limits,
        )
        return casadi.Function(f"ik_{'_'.join(group)}", [*target_syms, q_init], [res["x"]])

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
            cg.add(func.expand())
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
        if set(group_targets.keys()) != set(group):
            # Fall back to LM if caller only passed a subset of a coupled group.
            g_q, g_iters, g_ok, g_pos, g_ori, g_msg, _ = self._solve_group_lm(
                group_targets,
                q_base,
                q_base,
                low,
                high,
                max_iter=self.ik_config.max_iterations,
                pos_tol=pos_tol,
                ori_tol=ori_tol,
                max_restarts=self.ik_config.max_restarts,
            )
            return g_q, g_iters, g_ok, g_pos, g_ori, g_msg

        func = self._casadi_solvers[group]
        args: list[Any] = []
        for name in group:
            pose = group_targets[name]
            args.extend((pose.position, pose.rotation))
        args.append(q_base)

        try:
            sol_q = np.asarray(func(*args), dtype=float).reshape(-1)
        except Exception as exc:
            return q_base.copy(), 1, False, {}, {}, f"CasADi solve failed: {exc}"

        if sol_q.shape != (self.nq,) or not np.isfinite(sol_q).all():
            return q_base.copy(), 1, False, {}, {}, "CasADi returned non-finite solution"

        sol_q = np.clip(sol_q, low, high)
        q_indices, v_indices = self._group_joint_indices(group)
        data = self.kinematics.get_data()
        _, _, pos_errs, ori_errs, _ = self._eval_group_errors(
            sol_q, group_targets, data, compute_jacobians=False, v_indices=v_indices
        )
        ok = (
            (self.ik_config.pos_weight == 0.0 or max(pos_errs.values()) < pos_tol)
            and (self.ik_config.ori_weight == 0.0 or max(ori_errs.values()) < ori_tol)
        )
        q_out = q_base.copy()
        q_out[q_indices] = sol_q[q_indices]
        msg = "converged" if ok else "CasADi solution did not meet tolerance"
        return q_out, 1, ok, pos_errs, ori_errs, msg
