"""General-purpose differential / velocity IK with SVD adaptive damping and bounded QP."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Real
import threading

import numpy as np
import pinocchio as pin
from scipy.linalg.lapack import dposv
from scipy.optimize import lsq_linear

_ORIG_LSQ_LINEAR = lsq_linear

from .config import LineTrackingConfig, RobotConfig, VelocityIKConfig, resolve_task_weights
from .kinematics import RobotKinematics
from .types import StraightLine, Twist, Vector, VelocityResult, validate_vector3


@dataclass(frozen=True)
class _VelocityGroup:
    names: list[str]
    jac: np.ndarray
    target: np.ndarray
    ee_row_counts: tuple[int, ...]
    v_low: np.ndarray
    v_high: np.ndarray
    magnitude: float
    dq_unit: np.ndarray
    dq_qp_unit: np.ndarray
    dq_null: np.ndarray
    damping: float
    joint_scales: np.ndarray | None


@dataclass(frozen=True)
class _VelTaskSpec:
    mode_kind: str
    weights: np.ndarray
    pos_idx: np.ndarray
    ori_idx: np.ndarray
    active_idx: np.ndarray
    is_full_6d: bool


class GeneralVelocityIK:
    """Map measured joint positions and desired TCP twists to safe joint velocities.

    Solver features:
    - Driven by ``RobotConfig``: supports arbitrary single-arm, dual-arm, or
      waist-coupled fixed-base URDF robots without hardcoded joint/link names.
    - Reuses thread-local ``pin.Data`` instead of allocating on every control tick.
    - Solves decoupled kinematic chains independently so one arm's Jacobian norm
      never inflates the other arm's damping, while still sharing a synchronized
      task scaling factor across commanded end-effectors.
    - Supports partial 3D/4D/5D/6D task masks (``task_mode`` / ``task_weights``),
      per-joint acceleration limits (``max_joint_acc`` + ``prev_dq``), and
      nullspace posture + manipulability gradients.
    - Smooth SVD adaptive damping near singularities, with exact analytical
      unconstrained fast-path before bounded QP fallback.
    - Bounded QP mode (``limit_mode="qp"``) utilizes redundant DOFs when a joint
      approaches a position/velocity limit instead of collapsing ``scale`` to zero.
    - Configurable ``limit_tolerance`` safely clamps minor real-robot encoder noise
      near joint boundaries, and ``LineTrackingConfig`` parameterizes straight-line
      gains (including optional active hold when ``speed_m_s == 0``).
    """

    def __init__(
        self,
        robot_config: RobotConfig,
        velocity_config: VelocityIKConfig | None = None,
        line_config: LineTrackingConfig | None = None,
        *,
        kinematics: RobotKinematics | None = None,
        strict_urdf_check: bool = True,
        require_all_full_model_joints: bool = False,
    ) -> None:
        self.robot_config = robot_config
        self.velocity_config = velocity_config or VelocityIKConfig()
        self.line_config = line_config or LineTrackingConfig()
        self.kinematics = kinematics or RobotKinematics(
            robot_config, strict_urdf_check=strict_urdf_check
        )
        self._require_full = require_all_full_model_joints
        self._ee_configs = {ee.name: ee for ee in robot_config.end_effectors}
        self._default_task_specs: dict[str, _VelTaskSpec] = self._resolve_task_specs(
            tuple(self._ee_configs.keys()), None, None
        )
        self._scratch_tl = threading.local()
        self._manip_chain_cache: dict[
            tuple[int, tuple[str, ...], tuple[str, ...]],
            list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        ] = {}

        # Validate that every active joint has positive finite URDF velocity limits.
        caps = self.kinematics.velocity_limits
        for ee_name, v_idx in self.kinematics.ee_v_indices.items():
            if not np.isfinite(caps[v_idx]).all() or np.any(caps[v_idx] <= 0.0):
                raise ValueError(
                    f"end-effector '{ee_name}' joints need positive finite URDF velocity limits"
                )

        if self._require_full:
            self._full_model = self.kinematics.full_model.copy()
            full = self._full_model
            self._full_base_id = self.kinematics._resolve_frame_id(full, robot_config.base_frame)
            self._full_base_is_moving = int(full.frames[self._full_base_id].parentJoint) != 0
            if not self._full_base_is_moving:
                base_pl = full.frames[self._full_base_id].placement
                self._full_base_is_identity_rot = bool(
                    np.allclose(base_pl.rotation, np.eye(3), atol=1e-15)
                )
            else:
                self._full_base_is_identity_rot = False
            full_names = tuple(full.names)[1:]
            if len(full_names) != full.nq or full.nq != full.nv:
                raise ValueError(
                    "each movable joint must have one position and one velocity coordinate"
                )
            self._full_joint_ids = {name: i for i, name in enumerate(full_names, start=1)}
            self._full_lower = np.asarray(full.lowerPositionLimit, dtype=float).copy()
            self._full_upper = np.asarray(full.upperPositionLimit, dtype=float).copy()
            if (
                not np.isfinite(self._full_lower).all()
                or not np.isfinite(self._full_upper).all()
                or np.any(self._full_lower > self._full_upper)
            ):
                raise ValueError("invalid position limits in URDF")
            self.required_joint_names = tuple(
                sorted(full_names, key=lambda n: full.joints[self._full_joint_ids[n]].idx_q)
            )
            self._full_ee_ids = {
                ee.name: self.kinematics._attach_or_resolve_ee(full, ee)
                for ee in robot_config.end_effectors
            }
            self._full_vel_limits = np.asarray(full.velocityLimit, dtype=float).copy()
            self._full_tl = threading.local()
        else:
            self.required_joint_names = self.kinematics.active_joint_names

    def _get_full_data(self) -> pin.Data:
        data = getattr(self._full_tl, "data", None)
        if data is None:
            data = self._full_model.createData()
            self._full_tl.data = data
        return data

    def _get_scratch_data(self, model: pin.Model) -> pin.Data:
        cache = getattr(self._scratch_tl, "by_model", None)
        if cache is None:
            cache = {}
            self._scratch_tl.by_model = cache
        key = id(model)
        data = cache.get(key)
        if data is None:
            data = model.createData()
            cache[key] = data
        return data

    @staticmethod
    def _build_task_spec(mode: str, raw_weights: Sequence[float] | None) -> _VelTaskSpec:
        mode_kind, w6 = resolve_task_weights(mode, raw_weights)
        w = np.asarray(w6, dtype=float)
        pos_idx = np.flatnonzero(w[:3] > 0.0)
        ori_idx = np.flatnonzero((w[3:5] if mode_kind == "axis_free" else w[3:]) > 0.0)
        active_idx = np.flatnonzero(w > 0.0)
        is_full_6d = mode_kind == "cartesian" and active_idx.size == 6 and bool(np.all(w == 1.0))
        return _VelTaskSpec(
            mode_kind=mode_kind,
            weights=w,
            pos_idx=pos_idx,
            ori_idx=ori_idx,
            active_idx=active_idx,
            is_full_6d=is_full_6d,
        )

    def _resolve_task_specs(
        self,
        ee_names: Sequence[str],
        task_mode: str | Mapping[str, str] | None,
        task_weights: Sequence[float] | Mapping[str, Sequence[float]] | None,
    ) -> dict[str, _VelTaskSpec]:
        if task_mode is None and task_weights is None and hasattr(self, "_default_task_specs"):
            return self._default_task_specs
        cfg = self.velocity_config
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
        specs: dict[str, _VelTaskSpec] = {}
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

    def _parse_positions(self, positions: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray | None]:
        """Validate input joint map and return (q_reduced, optional q_full)."""
        tol = self.velocity_config.limit_tolerance
        if not isinstance(positions, Mapping):
            raise ValueError("positions must map joint names to measured positions")

        if self._require_full:
            try:
                q_full = np.asarray(
                    [positions[name] for name in self.required_joint_names], dtype=float
                )
            except KeyError as err:
                raise ValueError(f"missing measured joint position for {err.args[0]}") from err
            if q_full.shape != self._full_lower.shape or not np.isfinite(q_full).all():
                raise ValueError("each measured joint needs a finite scalar position")
            if np.any(q_full < self._full_lower - tol) or np.any(q_full > self._full_upper + tol):
                raise ValueError("measured joint position outside the URDF limits")
            q_full = np.clip(q_full, self._full_lower, self._full_upper)
            q_red = np.asarray(
                [q_full[self._full_model.joints[self._full_joint_ids[n]].idx_q]
                 for n in self.kinematics.active_joint_names],
                dtype=float,
            )
            return q_red, q_full

        q_red = self.kinematics.q_from_dict(
            positions, require_all=True, limit_tolerance=tol
        )
        return q_red, None

    def _parse_prev_dq(
        self,
        prev_dq: Mapping[str, float] | Sequence[float] | np.ndarray,
        joint_names: Sequence[str],
    ) -> np.ndarray:
        if isinstance(prev_dq, Mapping):
            vals = []
            for jn in joint_names:
                val = float(prev_dq.get(jn, 0.0))
                if not math.isfinite(val):
                    raise ValueError(f"non-finite prev_dq for joint '{jn}'")
                vals.append(val)
            return np.asarray(vals, dtype=float)
        arr = np.asarray(prev_dq, dtype=float).reshape(-1)
        if arr.shape != (self.kinematics.nq,) or not np.isfinite(arr).all():
            raise ValueError(
                f"prev_dq sequence must be a finite vector of length {self.kinematics.nq}"
            )
        return np.asarray(
            [arr[self.kinematics.joint_q_indices[jn]] for jn in joint_names], dtype=float
        )

    @staticmethod
    def _resolve_acc_limits(
        acc_cfg: float | Mapping[str, float],
        joint_names: Sequence[str],
    ) -> np.ndarray:
        if isinstance(acc_cfg, Mapping):
            vals = []
            for jn in joint_names:
                v = acc_cfg.get(jn)
                if v is None:
                    vals.append(math.inf)
                else:
                    if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v <= 0.0:
                        raise ValueError(f"max_joint_acc['{jn}'] must be positive and finite")
                    vals.append(float(v))
            return np.asarray(vals, dtype=float)
        if isinstance(acc_cfg, bool) or not isinstance(acc_cfg, Real) or not math.isfinite(acc_cfg) or acc_cfg <= 0.0:
            raise ValueError("max_joint_acc must be positive and finite")
        return np.full(len(joint_names), float(acc_cfg), dtype=float)

    def _tcp_in_base(self, positions: Mapping[str, float], ee_name: str) -> pin.SE3:
        if ee_name not in self.kinematics.ee_frame_ids:
            raise ValueError(
                f"unknown end-effector '{ee_name}'; available: {tuple(self.kinematics.ee_frame_ids)}"
            )
        q_red, q_full = self._parse_positions(positions)
        if self._require_full and q_full is not None:
            data = self._get_full_data()
            pin.framesForwardKinematics(self._full_model, data, q_full)
            return data.oMf[self._full_base_id].inverse() * data.oMf[self._full_ee_ids[ee_name]]

        data = self.kinematics.get_data()
        pin.framesForwardKinematics(self.kinematics.model, data, q_red)
        return (
            data.oMf[self.kinematics.base_frame_id].inverse()
            * data.oMf[self.kinematics.ee_frame_ids[ee_name]]
        )

    def _svd_damped_solve(
        self,
        jacobian: np.ndarray,
        target_unit: np.ndarray,
        posture: np.ndarray | None = None,
        *,
        joint_scales: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Reuse one SVD for the unit task, QP unconstrained unit step, true null velocity, and QP damping."""
        cfg = self.velocity_config
        jac_s = jacobian if joint_scales is None else (jacobian * joint_scales[None, :])
        u, s, vt = np.linalg.svd(jac_s, full_matrices=False)
        j_norm = float(s[0]) if len(s) > 0 else 0.0
        lam_min = cfg.min_damping * max(1.0, j_norm)
        lam_max = max(lam_min, cfg.max_damping * max(1.0, j_norm))

        if cfg.singularity_threshold > 0.0:
            ratio = np.minimum(s / cfg.singularity_threshold, 1.0)
            lam_sq = lam_min * lam_min + (1.0 - ratio * ratio) * (lam_max * lam_max - lam_min * lam_min)
        else:
            lam_sq = np.full_like(s, lam_min * lam_min)

        ut_target = u.T @ target_unit
        damped_inv = s / (s * s + lam_sq)
        qp_lam_sq = float(lam_sq[-1]) if s.size else (lam_max * lam_max)
        qp_damped_inv = s / (s * s + qp_lam_sq)

        dq_unit = vt.T @ (damped_inv * ut_target)
        dq_qp_unit = vt.T @ (qp_damped_inv * ut_target)
        dq_null = np.zeros_like(dq_unit)
        if posture is not None:
            posture_s = posture if joint_scales is None else (posture / joint_scales)
            # A damped pseudoinverse would leak posture motion into the Cartesian task.
            rank_tol = np.finfo(float).eps * max(jac_s.shape) * j_norm
            row_space = vt[s > rank_tol]
            if len(row_space) < len(posture_s):
                dq_null = posture_s - row_space.T @ (row_space @ posture_s)
        if joint_scales is not None:
            dq_unit = joint_scales * dq_unit
            dq_qp_unit = joint_scales * dq_qp_unit
            dq_null = joint_scales * dq_null
        return dq_unit, dq_qp_unit, dq_null, math.sqrt(qp_lam_sq)

    @staticmethod
    def _scale_interval_to_bounds(
        dq: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
    ) -> tuple[float, float]:
        """Exact feasible interval [alpha_lo, alpha_hi] in [0, 1] with low <= alpha * dq <= high."""
        alpha_lo = 0.0
        alpha_hi = 1.0
        for d, lo, hi in zip(dq.tolist(), low.tolist(), high.tolist()):
            if d > 0.0:
                j_lo = lo / d
                j_hi = hi / d
            elif d < 0.0:
                j_lo = hi / d
                j_hi = lo / d
            else:
                if lo > 1e-12 or hi < -1e-12:
                    return 1.0, 0.0
                continue
            if j_lo > alpha_lo:
                alpha_lo = j_lo
            if j_hi < alpha_hi:
                alpha_hi = j_hi
            if alpha_lo > alpha_hi + 1e-12:
                return 1.0, 0.0
        if alpha_lo > alpha_hi:
            mid = 0.5 * (alpha_lo + alpha_hi)
            alpha_lo = alpha_hi = min(1.0, max(0.0, mid))
        return alpha_lo, alpha_hi

    @staticmethod
    def _scale_to_bounds(dq: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
        """Largest factor in [0, 1] fitting a velocity into available headroom."""
        alpha_lo, alpha_hi = GeneralVelocityIK._scale_interval_to_bounds(dq, low, high)
        return alpha_hi if alpha_lo <= alpha_hi else 0.0

    def _compute_group_bounds(
        self,
        q_sub: np.ndarray,
        lower_sub: np.ndarray,
        upper_sub: np.ndarray,
        vel_limit_sub: np.ndarray,
        *,
        prev_dq_sub: np.ndarray | None = None,
        acc_limit_sub: np.ndarray | None = None,
        step_dt: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.velocity_config
        v_cap = vel_limit_sub * cfg.joint_velocity_scale
        dist_upper = np.maximum(0.0, upper_sub - q_sub)
        dist_lower = np.maximum(0.0, q_sub - lower_sub)
        v_high_hard = np.minimum(v_cap, dist_upper / cfg.horizon_s)
        v_low_hard = -np.minimum(v_cap, dist_lower / cfg.horizon_s)
        if prev_dq_sub is None or acc_limit_sub is None or step_dt is None:
            return v_low_hard, v_high_hard
        delta_v = acc_limit_sub * step_dt
        v_low = np.maximum(v_low_hard, prev_dq_sub - delta_v)
        v_high = np.minimum(v_high_hard, prev_dq_sub + delta_v)
        inverted = v_low > v_high
        if np.any(inverted):
            clamped = np.clip(prev_dq_sub, v_low_hard, v_high_hard)
            v_low = np.where(inverted, clamped, v_low)
            v_high = np.where(inverted, clamped, v_high)
        return v_low, v_high

    def _twist_error_ok(
        self,
        jacobian: np.ndarray,
        velocity: np.ndarray,
        target: np.ndarray,
        ee_row_counts: tuple[int, ...] | None = None,
    ) -> bool:
        achieved = jacobian @ velocity
        if ee_row_counts is None or (len(ee_row_counts) == 1):
            err = float(np.linalg.norm(achieved - target))
            ref = float(np.linalg.norm(target))
            allowed = self.velocity_config.max_relative_twist_error * ref + 1e-12
            return bool(math.isfinite(err) and err <= allowed)

        n_ee = len(ee_row_counts)
        errors = np.empty(n_ee, dtype=float)
        ee_norms = np.empty(n_ee, dtype=float)
        row = 0
        for i, count in enumerate(ee_row_counts):
            sl = slice(row, row + count)
            diff = achieved[sl] - target[sl]
            req = target[sl]
            errors[i] = float(np.linalg.norm(diff))
            ee_norms[i] = float(np.linalg.norm(req))
            row += count
        group_ref = float(np.max(ee_norms)) if ee_norms.size else 0.0
        ref_norms = np.where(ee_norms > 0.0, ee_norms, 0.1 * group_ref)
        allowed = self.velocity_config.max_relative_twist_error * ref_norms + 1e-12
        return bool(np.isfinite(errors).all() and np.all(errors <= allowed))

    @staticmethod
    def _solve_box_qp_active_set(
        h_mat: np.ndarray,
        g_vec: np.ndarray,
        v_low: np.ndarray,
        v_high: np.ndarray,
        x_init: np.ndarray,
    ) -> np.ndarray | None:
        """Exact primal active-set Cholesky solver for small strictly convex box-QPs.

        Minimizes 0.5 * x^T H x - g^T x subject to v_low <= x <= v_high.
        Returns None on degenerate / slow cases so caller falls back to lsq_linear.
        """
        n = x_init.size
        x = np.clip(x_init, v_low, v_high)
        # Active set state: -1 = lower bound, 0 = free, +1 = upper bound.
        state = np.zeros(n, dtype=np.int8)
        tol = 1e-11
        state[x <= v_low + tol] = -1
        state[x >= v_high - tol] = 1
        fixed_eq = (v_high - v_low) <= tol
        state[fixed_eq] = -1
        x[fixed_eq] = v_low[fixed_eq]

        max_iters = 2 * n + 8
        for _ in range(max_iters):
            free_idx = np.flatnonzero(state == 0)
            if free_idx.size > 0:
                act_idx = np.flatnonzero(state != 0)
                rhs = g_vec[free_idx].copy()
                if act_idx.size > 0:
                    rhs -= h_mat[np.ix_(free_idx, act_idx)] @ x[act_idx]
                h_ff = h_mat[np.ix_(free_idx, free_idx)]
                _, x_f_star, info = dposv(h_ff, rhs, lower=0, overwrite_a=0, overwrite_b=0)
                if info != 0 or not np.isfinite(x_f_star).all():
                    return None
                lo_f = v_low[free_idx]
                hi_f = v_high[free_idx]
                if np.any(x_f_star < lo_f - tol) or np.any(x_f_star > hi_f + tol):
                    p_f = x_f_star - x[free_idx]
                    alpha = 1.0
                    block_pos = -1
                    block_side = 0
                    for local_i in range(free_idx.size):
                        pi = float(p_f[local_i])
                        xi = float(x[free_idx[local_i]])
                        if pi < -1e-15:
                            a_cand = (float(lo_f[local_i]) - xi) / pi
                            if a_cand < alpha:
                                alpha = a_cand
                                block_pos = local_i
                                block_side = -1
                        elif pi > 1e-15:
                            a_cand = (float(hi_f[local_i]) - xi) / pi
                            if a_cand < alpha:
                                alpha = a_cand
                                block_pos = local_i
                                block_side = 1
                    alpha = max(0.0, min(1.0, alpha))
                    x[free_idx] = np.clip(x[free_idx] + alpha * p_f, lo_f, hi_f)
                    if block_pos >= 0:
                        gi = int(free_idx[block_pos])
                        state[gi] = block_side
                        x[gi] = v_low[gi] if block_side < 0 else v_high[gi]
                    continue
                x[free_idx] = np.clip(x_f_star, lo_f, hi_f)

            # Check KKT optimality on active bounds: grad = H x - g.
            grad = h_mat @ x - g_vec
            worst_viol = 0.0
            release_idx = -1
            for i in range(n):
                if fixed_eq[i]:
                    continue
                st = int(state[i])
                if st == -1 and grad[i] < -tol:
                    viol = -float(grad[i])
                    if viol > worst_viol:
                        worst_viol = viol
                        release_idx = i
                elif st == 1 and grad[i] > tol:
                    viol = float(grad[i])
                    if viol > worst_viol:
                        worst_viol = viol
                        release_idx = i
            if release_idx < 0:
                return x
            state[release_idx] = 0
        return None

    def _bounded_qp(
        self,
        groups: Sequence[_VelocityGroup],
        scale: float,
    ) -> dict[str, float] | None:
        """Track a prescribed common scale, allowing redundant joints to redistribute motion."""
        velocities: dict[str, float] = {}
        for g in groups:
            target = scale * g.target
            # Analytical unconstrained global optimum of the strictly convex QP:
            # exact to machine precision whenever it lies inside the velocity box.
            dq_star = scale * g.magnitude * g.dq_qp_unit + g.dq_null
            if np.all(dq_star >= g.v_low) and np.all(dq_star <= g.v_high):
                if not self._twist_error_ok(g.jac, dq_star, target, g.ee_row_counts):
                    return None
                velocities.update(zip(g.names, dq_star.tolist()))
                continue

            # Fast exact active-set Cholesky box-QP for small systems (avoids scipy overhead).
            n_dof = len(g.names)
            if n_dof <= 24 and lsq_linear is _ORIG_LSQ_LINEAR:
                h_mat = g.jac.T @ g.jac
                if g.joint_scales is None:
                    d2 = g.damping * g.damping
                    h_mat.flat[:: n_dof + 1] += d2
                    g_vec = g.jac.T @ target + d2 * g.dq_null
                else:
                    inv_s2 = (g.damping / g.joint_scales) ** 2
                    h_mat.flat[:: n_dof + 1] += inv_s2
                    g_vec = g.jac.T @ target + inv_s2 * g.dq_null
                x_as = self._solve_box_qp_active_set(h_mat, g_vec, g.v_low, g.v_high, dq_star)
                if x_as is not None and np.isfinite(x_as).all():
                    if not self._twist_error_ok(g.jac, x_as, target, g.ee_row_counts):
                        return None
                    velocities.update(zip(g.names, x_as.tolist()))
                    continue

            if g.joint_scales is None:
                reg = g.damping * np.eye(n_dof)
                b_reg = g.damping * g.dq_null
            else:
                inv_s = g.damping / g.joint_scales
                reg = np.diag(inv_s)
                b_reg = inv_s * g.dq_null
            a_aug = np.vstack((g.jac, reg))
            b_aug = np.concatenate((target, b_reg))
            res = lsq_linear(a_aug, b_aug, bounds=(g.v_low, g.v_high), lsmr_tol="auto")
            if not res.success or not np.isfinite(res.x).all():
                return None
            if not self._twist_error_ok(g.jac, res.x, target, g.ee_row_counts):
                return None
            velocities.update(zip(g.names, res.x.tolist()))
        return velocities

    def _alpha_qp(
        self,
        groups: Sequence[_VelocityGroup],
    ) -> tuple[float, dict[str, float]] | None:
        """Find one synchronized scale alongside all groups' bounded velocities."""
        n = sum(len(g.names) for g in groups)
        m = sum(g.target.size for g in groups)
        a = np.zeros((m + n + 1, n + 1))
        b = np.zeros(m + n + 1)
        low, high = np.empty(n + 1), np.empty(n + 1)
        row = col = 0
        for g in groups:
            task = slice(row, row + g.target.size)
            dofs = slice(col, col + len(g.names))
            regularizer = slice(m + col, m + col + len(g.names))
            # Prioritize J dq = alpha * target over the preference for alpha = 1.
            weight = 1e4 / max(g.magnitude, 1e-12)
            a[task, dofs] = weight * g.jac
            a[task, -1] = -weight * g.target
            if g.joint_scales is None:
                a[regularizer, dofs] = g.damping * np.eye(len(g.names))
                b[regularizer] = g.damping * g.dq_null
            else:
                inv_s = g.damping / g.joint_scales
                a[regularizer, dofs] = np.diag(inv_s)
                b[regularizer] = inv_s * g.dq_null
            low[dofs], high[dofs] = g.v_low, g.v_high
            row += g.target.size
            col += len(g.names)
        a[-1, -1] = b[-1] = 1.0
        low[-1], high[-1] = 0.0, 1.0
        res = lsq_linear(a, b, bounds=(low, high), method="bvls")
        if not res.success or not np.isfinite(res.x).all():
            return None
        alpha = float(res.x[-1])
        if not 0.0 < alpha <= 1.0:
            return None
        velocities: dict[str, float] = {}
        col = 0
        for g in groups:
            dq = res.x[col : col + len(g.names)]
            if not self._twist_error_ok(g.jac, dq, alpha * g.target, g.ee_row_counts):
                return None
            velocities.update(zip(g.names, dq.tolist()))
            col += len(g.names)
        return alpha, velocities

    def _build_ee_task_rows(
        self,
        model: pin.Model,
        data: pin.Data,
        base_id: int,
        ee_id: int,
        v_idx: np.ndarray,
        *,
        base_is_moving: bool,
        base_is_identity_rot: bool,
        twist: Twist,
        lin: np.ndarray,
        ang: np.ndarray,
        spec: _VelTaskSpec,
        tool_mount: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        w_ang = self.velocity_config.angular_weight_m
        tool_axes = twist.frame == "tool"
        if spec.is_full_6d:
            jac_ee = self.kinematics._relative_jacobian(
                model, data, base_id, ee_id, v_idx,
                base_is_moving=base_is_moving,
                tool_axes=tool_axes,
                base_is_identity_rot=base_is_identity_rot,
                tool_mount=tool_mount,
            )
            jac_ee[3:] *= w_ang
            return jac_ee, np.concatenate((lin, w_ang * ang))

        if spec.mode_kind == "axis_free":
            jac_lin_full = self.kinematics._relative_jacobian(
                model, data, base_id, ee_id, v_idx,
                base_is_moving=base_is_moving,
                tool_axes=tool_axes,
                base_is_identity_rot=base_is_identity_rot,
                tool_mount=tool_mount,
            )
            row_parts: list[np.ndarray] = []
            tgt_parts: list[np.ndarray] = []
            if spec.pos_idx.size:
                wp = spec.weights[spec.pos_idx]
                row_parts.append(wp[:, None] * jac_lin_full[spec.pos_idx])
                tgt_parts.append(wp * lin[spec.pos_idx])
            if spec.ori_idx.size:
                if tool_axes:
                    jac_ang_tool = jac_lin_full[3:]
                    ang_tool = ang
                else:
                    # Project base-frame angular Jacobian & twist into physical tool axes so tool-Z spin is free.
                    r_base_ee = (data.oMf[base_id].inverse() * data.oMf[ee_id]).rotation
                    if tool_mount is not None:
                        r_base_ee = r_base_ee @ tool_mount[1]
                    jac_ang_tool = r_base_ee.T @ jac_lin_full[3:]
                    ang_tool = r_base_ee.T @ ang
                wo = spec.weights[3 + spec.ori_idx] * w_ang
                row_parts.append(wo[:, None] * jac_ang_tool[spec.ori_idx])
                tgt_parts.append(wo * ang_tool[spec.ori_idx])
            jac_out = row_parts[0] if len(row_parts) == 1 else np.vstack(row_parts)
            tgt_out = tgt_parts[0] if len(tgt_parts) == 1 else np.concatenate(tgt_parts)
            return jac_out, tgt_out

        if spec.mode_kind == "position_yaw":
            # Always express position_yaw in base axes so yaw constrains base-Z rotation
            # even when the incoming Twist is specified in tool axes.
            jac_ee = self.kinematics._relative_jacobian(
                model, data, base_id, ee_id, v_idx,
                base_is_moving=base_is_moving,
                tool_axes=False,
                base_is_identity_rot=base_is_identity_rot,
                tool_mount=tool_mount,
            )
            if tool_axes:
                r_base_ee = (data.oMf[base_id].inverse() * data.oMf[ee_id]).rotation
                if tool_mount is not None:
                    r_base_ee = r_base_ee @ tool_mount[1]
                lin_b = r_base_ee @ lin
                ang_b = r_base_ee @ ang
            else:
                lin_b = lin
                ang_b = ang
            jac_ee[3:] *= w_ang
            vec = np.concatenate((lin_b, w_ang * ang_b))
            idx = spec.active_idx
            w_act = spec.weights[idx]
            return w_act[:, None] * jac_ee[idx], w_act * vec[idx]

        # General masked 6D Cartesian task (position_only, orientation_only, custom).
        jac_ee = self.kinematics._relative_jacobian(
            model, data, base_id, ee_id, v_idx,
            base_is_moving=base_is_moving,
            tool_axes=tool_axes,
            base_is_identity_rot=base_is_identity_rot,
            tool_mount=tool_mount,
        )
        jac_ee[3:] *= w_ang
        vec = np.concatenate((lin, w_ang * ang))
        idx = spec.active_idx
        w_act = spec.weights[idx]
        return w_act[:, None] * jac_ee[idx], w_act * vec[idx]

    def _manipulability_gradient(
        self,
        model: pin.Model,
        data_cur: pin.Data,
        q_vec: np.ndarray,
        g_joints: Sequence[str],
        q_idx: np.ndarray,
        v_idx: np.ndarray,
        base_id: int,
        base_is_moving: bool,
        base_is_identity_rot: bool,
        ee_id_map: Mapping[str, int],
        group_ees: Sequence[str],
        command_map: Mapping[str, Twist],
        lin_by_ee: Mapping[str, np.ndarray],
        ang_by_ee: Mapping[str, np.ndarray],
        task_specs: Mapping[str, _VelTaskSpec],
        jac_base: np.ndarray,
        joint_scales: np.ndarray | None,
        tool_mounts: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> np.ndarray:
        """Compute exact analytical gradient of 0.5 * log det(J_s J_s^T + eps I).

        Uses closed-form spatial Lie-bracket derivatives dJ/dq_k with zero extra
        Pinocchio FK/Jacobian passes whenever all task rows are fixed in base axes
        (or full-6D tool axes, which is orthogonally invariant), falling back to
        forward finite differences for moving bases or rotated partial task frames.
        """
        can_analytic = (not base_is_moving) and all(
            (task_specs[name].mode_kind in ("cartesian", "position_yaw"))
            and (command_map[name].frame == "base" or task_specs[name].is_full_6d)
            for name in group_ees
        )
        n_g = len(g_joints)
        if can_analytic and n_g > 0:
            w_ang = self.velocity_config.angular_weight_m
            cache_key = (id(model), tuple(g_joints), tuple(group_ees))
            chain_masks = self._manip_chain_cache.get(cache_key)
            if chain_masks is None:
                jid_map = (
                    self._full_joint_ids
                    if (self._require_full and model is self._full_model)
                    else self.kinematics.joint_ids
                )
                g_jids = [int(jid_map[jn]) for jn in g_joints]
                sup_sets = [set(int(x) for x in model.supports[jid]) for jid in g_jids]
                chain_masks = []
                for name in group_ees:
                    ee_jset = set(self.kinematics.ee_joint_names[name])
                    in_ee = np.array([jn in ee_jset for jn in g_joints], dtype=bool)
                    k_anc_i = np.zeros((n_g, n_g), dtype=bool)
                    k_eq_i = np.zeros((n_g, n_g), dtype=bool)
                    for k in range(n_g):
                        if not in_ee[k]:
                            continue
                        jid_k = g_jids[k]
                        for i in range(n_g):
                            if not in_ee[i]:
                                continue
                            if k == i:
                                k_eq_i[k, i] = True
                            elif jid_k in sup_sets[i]:
                                k_anc_i[k, i] = True
                    chain_masks.append((k_anc_i, k_anc_i | k_eq_i, k_anc_i.T))
                self._manip_chain_cache[cache_key] = chain_masks

            ee_jfulls: list[tuple[np.ndarray, _VelTaskSpec]] = []
            j_work_rows: list[np.ndarray] = []
            for name in group_ees:
                spec = task_specs[name]
                tm = None if tool_mounts is None else tool_mounts.get(name)
                j6 = self.kinematics._relative_jacobian(
                    model, data_cur, base_id, ee_id_map[name], v_idx,
                    base_is_moving=False,
                    tool_axes=False,
                    base_is_identity_rot=base_is_identity_rot,
                    tool_mount=tm,
                )
                ee_jfulls.append((j6, spec))
                j6_w = j6.copy()
                j6_w[3:] *= w_ang
                if spec.is_full_6d:
                    j_work_rows.append(j6_w)
                else:
                    idx = spec.active_idx
                    j_work_rows.append(spec.weights[idx, None] * j6_w[idx])

            j_work = j_work_rows[0] if len(j_work_rows) == 1 else np.vstack(j_work_rows)
            js0 = j_work if joint_scales is None else (j_work * joint_scales[None, :])
            m = js0.shape[0]
            m_mat = js0 @ js0.T
            m_mat.flat[:: m + 1] += 1e-12
            _, w_mat, info = dposv(m_mat, js0, lower=0, overwrite_a=0, overwrite_b=0)
            if info == 0 and np.isfinite(w_mat).all():
                if joint_scales is not None:
                    w_mat = w_mat * joint_scales[None, :]
                grad = np.zeros(n_g, dtype=float)
                r0 = 0
                for (j6, spec), (k_anc_i, k_anc_eq_i, i_anc_k) in zip(ee_jfulls, chain_masks):
                    r_cnt = 6 if spec.is_full_6d else spec.active_idx.size
                    w_ee = w_mat[r0 : r0 + r_cnt]
                    r0 += r_cnt

                    # Map weighted sensitivity rows back into a (6, n_g) array matching raw j6.
                    if spec.is_full_6d:
                        w6 = w_ee.copy()
                        w6[3:] *= w_ang
                    else:
                        w6 = np.zeros((6, n_g), dtype=float)
                        idx = spec.active_idx
                        w6[idx] = spec.weights[idx, None] * w_ee
                        w6[3:] *= w_ang

                    # Vectorized cross products: wk_x_ui[:, k, i] = w_k x u_i (shape (3, n_g, n_g)).
                    u0, u1, u2 = j6[0], j6[1], j6[2]
                    w0, w1, w2 = j6[3], j6[4], j6[5]
                    c_wu0 = w1[:, None] * u2[None, :] - w2[:, None] * u1[None, :]
                    c_wu1 = w2[:, None] * u0[None, :] - w0[:, None] * u2[None, :]
                    c_wu2 = w0[:, None] * u1[None, :] - w1[:, None] * u0[None, :]

                    # d(u_i)/dq_k = (w_k x u_i) if k <= i else (w_i x u_k) if i < k.
                    # Note (w_i x u_k) at (k, i) is simply c_wu.T!
                    du0 = np.where(k_anc_eq_i, c_wu0, 0.0) + np.where(i_anc_k, c_wu0.T, 0.0)
                    du1 = np.where(k_anc_eq_i, c_wu1, 0.0) + np.where(i_anc_k, c_wu1.T, 0.0)
                    du2 = np.where(k_anc_eq_i, c_wu2, 0.0) + np.where(i_anc_k, c_wu2.T, 0.0)
                    grad += du0 @ w6[0] + du1 @ w6[1] + du2 @ w6[2]

                    if np.any(w6[3:]):
                        c_ww0 = w1[:, None] * w2[None, :] - w2[:, None] * w1[None, :]
                        c_ww1 = w2[:, None] * w0[None, :] - w0[:, None] * w2[None, :]
                        c_ww2 = w0[:, None] * w1[None, :] - w1[:, None] * w0[None, :]
                        dw0 = np.where(k_anc_i, c_ww0, 0.0)
                        dw1 = np.where(k_anc_i, c_ww1, 0.0)
                        dw2 = np.where(k_anc_i, c_ww2, 0.0)
                        grad += dw0 @ w6[3] + dw1 @ w6[4] + dw2 @ w6[5]

                if joint_scales is not None:
                    grad *= joint_scales * joint_scales
                return grad

        # Fallback: forward finite differences for moving base / tool-rotated partial tasks.
        data = self._get_scratch_data(model)
        eps_q = 1e-4
        m = jac_base.shape[0]
        eye_m = 1e-12 * np.eye(m, dtype=float)
        js0 = jac_base if joint_scales is None else (jac_base * joint_scales[None, :])
        _, logdet0 = np.linalg.slogdet(js0 @ js0.T + eye_m)
        grad = np.zeros(len(q_idx), dtype=float)
        q_pert = q_vec.copy()
        for k in range(len(q_idx)):
            step = eps_q if joint_scales is None else (eps_q * float(joint_scales[k]))
            qi = int(q_idx[k])
            orig = float(q_pert[qi])
            q_pert[qi] = orig + step
            pin.computeJointJacobians(model, data, q_pert)
            pin.updateFramePlacements(model, data)
            rows = [
                self._build_ee_task_rows(
                    model, data, base_id, ee_id_map[name], v_idx,
                    base_is_moving=base_is_moving,
                    base_is_identity_rot=base_is_identity_rot,
                    twist=command_map[name],
                    lin=lin_by_ee[name],
                    ang=ang_by_ee[name],
                    spec=task_specs[name],
                    tool_mount=None if tool_mounts is None else tool_mounts.get(name),
                )[0]
                for name in group_ees
            ]
            j_p = rows[0] if len(rows) == 1 else np.vstack(rows)
            js_p = j_p if joint_scales is None else (j_p * joint_scales[None, :])
            _, logdet_p = np.linalg.slogdet(js_p @ js_p.T + eye_m)
            grad[k] = 0.5 * (logdet_p - logdet0) / step
            q_pert[qi] = orig
        if joint_scales is not None:
            grad *= joint_scales * joint_scales
        return grad

    def solve(
        self,
        positions: Mapping[str, float],
        twists: Mapping[str, Twist],
        *,
        prev_dq: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        dt: float | None = None,
        max_joint_acc: float | Mapping[str, float] | None = None,
        task_mode: str | Mapping[str, str] | None = None,
        task_weights: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
        tool_mounts: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> VelocityResult:
        """Solve joint velocities for one or more named end-effector twists."""
        q_red, q_full = self._parse_positions(positions)
        if not isinstance(twists, Mapping) or not twists:
            raise ValueError("supply at least one end-effector twist")

        commands: list[tuple[str, Twist]] = []
        for ee_name, twist in twists.items():
            if ee_name not in self.kinematics.ee_frame_ids:
                raise ValueError(
                    f"unknown end-effector '{ee_name}'; available: {tuple(self.kinematics.ee_frame_ids)}"
                )
            if not isinstance(twist, Twist) or twist.frame not in ("base", "tool"):
                raise ValueError("each command must be a Twist in base or tool axes")
            commands.append((ee_name, twist))

        cfg = self.velocity_config
        task_specs = self._resolve_task_specs([n for n, _ in commands], task_mode, task_weights)

        acc_cfg = max_joint_acc if max_joint_acc is not None else cfg.max_joint_acc
        step_dt: float | None = None
        if dt is not None:
            if isinstance(dt, bool) or not isinstance(dt, Real) or not math.isfinite(dt) or dt <= 0.0:
                raise ValueError("dt must be positive and finite")
            step_dt = float(dt)
        elif acc_cfg is not None and prev_dq is not None:
            step_dt = float(cfg.dt if cfg.dt is not None else cfg.horizon_s)

        # Preserve deterministic ordering of output joints across commanded EEs.
        ordered_joint_names: list[str] = []
        seen_joints: set[str] = set()
        for ee_name, _ in commands:
            for jn in self.kinematics.ee_joint_names[ee_name]:
                if jn not in seen_joints:
                    seen_joints.add(jn)
                    ordered_joint_names.append(jn)
        zero_velocities = dict.fromkeys(ordered_joint_names, 0.0)

        lin_by_ee: dict[str, np.ndarray] = {}
        ang_by_ee: dict[str, np.ndarray] = {}
        max_raw_mag = 0.0
        for ee_name, twist in commands:
            lin = validate_vector3(twist.linear_m_s, "linear_m_s")
            ang = validate_vector3(twist.angular_rad_s, "angular_rad_s")
            lin_by_ee[ee_name] = lin
            ang_by_ee[ee_name] = ang
            spec = task_specs[ee_name]
            if spec.pos_idx.size:
                max_raw_mag = max(max_raw_mag, float(np.max(np.abs(lin[spec.pos_idx]))))
            if spec.ori_idx.size:
                max_raw_mag = max(max_raw_mag, float(np.max(np.abs(ang))))

        if max_raw_mag == 0.0:
            if acc_cfg is not None and prev_dq is not None and step_dt is not None:
                prev_all = self._parse_prev_dq(prev_dq, ordered_joint_names)
                acc_all = self._resolve_acc_limits(acc_cfg, ordered_joint_names)
                q_idx_all = np.array(
                    [self.kinematics.joint_q_indices[jn] for jn in ordered_joint_names], dtype=int
                )
                v_idx_all = np.array(
                    [self.kinematics.joint_v_indices[jn] for jn in ordered_joint_names], dtype=int
                )
                v_lo, v_hi = self._compute_group_bounds(
                    q_red[q_idx_all],
                    self.kinematics.lower_limits[q_idx_all],
                    self.kinematics.upper_limits[q_idx_all],
                    self.kinematics.velocity_limits[v_idx_all],
                    prev_dq_sub=prev_all,
                    acc_limit_sub=acc_all,
                    step_dt=step_dt,
                )
                dq_decel = np.clip(0.0, v_lo, v_hi)
                return VelocityResult(
                    True, dict(zip(ordered_joint_names, dq_decel.tolist())), 1.0, "zero twist"
                )
            return VelocityResult(True, zero_velocities, 1.0, "zero twist")

        # Compute forward kinematics and Jacobians once using reusable thread-local Data.
        if self._require_full and q_full is not None:
            model = self._full_model
            data = self._get_full_data()
            pin.computeJointJacobians(model, data, q_full)
            pin.updateFramePlacements(model, data)
            base_id = self._full_base_id
            base_is_moving = self._full_base_is_moving
            base_is_identity_rot = self._full_base_is_identity_rot
            ee_id_map = self._full_ee_ids
            q_vec = q_full
            lower_all = self._full_lower
            upper_all = self._full_upper
            vel_lim_all = self._full_vel_limits
            q_idx_of = lambda jn: int(model.joints[self._full_joint_ids[jn]].idx_q)
            v_idx_of = lambda jn: int(model.joints[self._full_joint_ids[jn]].idx_v)
        else:
            model = self.kinematics.model
            data = self.kinematics.get_data()
            pin.computeJointJacobians(model, data, q_red)
            pin.updateFramePlacements(model, data)
            base_id = self.kinematics.base_frame_id
            base_is_moving = self.kinematics._base_is_moving
            base_is_identity_rot = self.kinematics._base_is_identity_rot
            ee_id_map = self.kinematics.ee_frame_ids
            q_vec = q_red
            lower_all = self.kinematics.lower_limits
            upper_all = self.kinematics.upper_limits
            vel_lim_all = self.kinematics.velocity_limits
            q_idx_of = lambda jn: self.kinematics.joint_q_indices[jn]
            v_idx_of = lambda jn: self.kinematics.joint_v_indices[jn]

        command_map = dict(commands)

        group_data: list[_VelocityGroup] = []
        idle_decel: dict[str, float] = {}
        for group in self.kinematics.ee_groups:
            group_ees = [name for name in group if name in command_map]
            if not group_ees:
                continue

            g_joints: list[str] = []
            g_seen: set[str] = set()
            for name in group_ees:
                for jn in self.kinematics.ee_joint_names[name]:
                    if jn not in g_seen:
                        g_seen.add(jn)
                        g_joints.append(jn)

            q_idx = np.array([q_idx_of(jn) for jn in g_joints], dtype=int)
            v_idx = np.array([v_idx_of(jn) for jn in g_joints], dtype=int)
            rows: list[np.ndarray] = []
            target_parts: list[np.ndarray] = []
            row_counts: list[int] = []
            for name in group_ees:
                j_ee, t_ee = self._build_ee_task_rows(
                    model, data, base_id, ee_id_map[name], v_idx,
                    base_is_moving=base_is_moving,
                    base_is_identity_rot=base_is_identity_rot,
                    twist=command_map[name],
                    lin=lin_by_ee[name],
                    ang=ang_by_ee[name],
                    spec=task_specs[name],
                    tool_mount=None if tool_mounts is None else tool_mounts.get(name),
                )
                rows.append(j_ee)
                target_parts.append(t_ee)
                row_counts.append(t_ee.size)

            jac = rows[0] if len(rows) == 1 else np.vstack(rows)
            if not np.isfinite(jac).all():
                return VelocityResult(False, zero_velocities, 0.0, "nonfinite Jacobian")
            target = target_parts[0] if len(target_parts) == 1 else np.concatenate(target_parts)
            t_mag = float(np.max(np.abs(target)))

            prev_sub = self._parse_prev_dq(prev_dq, g_joints) if (prev_dq is not None and acc_cfg is not None) else None
            acc_sub = self._resolve_acc_limits(acc_cfg, g_joints) if (prev_dq is not None and acc_cfg is not None) else None
            v_low, v_high = self._compute_group_bounds(
                q_vec[q_idx], lower_all[q_idx], upper_all[q_idx], vel_lim_all[v_idx],
                prev_dq_sub=prev_sub, acc_limit_sub=acc_sub, step_dt=step_dt,
            )

            if t_mag == 0.0:
                if prev_sub is not None:
                    idle_decel.update(zip(g_joints, np.clip(0.0, v_low, v_high).tolist()))
                continue

            red_idx = np.array([self.kinematics.joint_q_indices[jn] for jn in g_joints], dtype=int)
            joint_scales: np.ndarray | None = None
            if self.kinematics.is_mixed_chain:
                pris = self.kinematics.prismatic_mask[red_idx]
                rev = self.kinematics.revolute_mask[red_idx]
                if np.any(pris) and np.any(rev):
                    joint_scales = np.where(pris, cfg.prismatic_scale_m, 1.0)

            posture: np.ndarray | None = None
            if cfg.posture_gain > 0.0:
                posture = cfg.posture_gain * (self.kinematics.nominal_q[red_idx] - q_vec[q_idx])
            if cfg.manipulability_gain > 0.0 and len(g_joints) > jac.shape[0]:
                m_grad = self._manipulability_gradient(
                    model, data, q_vec, g_joints, q_idx, v_idx, base_id, base_is_moving,
                    base_is_identity_rot, ee_id_map, group_ees, command_map, lin_by_ee,
                    ang_by_ee, task_specs, jac, joint_scales, tool_mounts=tool_mounts,
                )
                m_term = cfg.manipulability_gain * m_grad
                posture = m_term if posture is None else (posture + m_term)

            try:
                dq_unit, dq_qp_unit, dq_null, damping = self._svd_damped_solve(
                    jac, target / t_mag, posture, joint_scales=joint_scales
                )
            except np.linalg.LinAlgError:
                return VelocityResult(False, zero_velocities, 0.0, "velocity IK solve failed")
            group_data.append(
                _VelocityGroup(
                    g_joints, jac, target, tuple(row_counts), v_low, v_high,
                    t_mag, dq_unit, dq_qp_unit, dq_null, damping, joint_scales,
                )
            )

        base_velocities = zero_velocities | idle_decel if idle_decel else zero_velocities
        if not group_data:
            return VelocityResult(True, base_velocities, 1.0, "zero twist")

        if cfg.limit_mode == "qp":
            full = self._bounded_qp(group_data, 1.0)
            if full is not None:
                return VelocityResult(True, base_velocities | full, 1.0, "twist followed")

        # Only primary Cartesian motion determines the common scale interval [global_lo, global_hi].
        global_lo = 0.0
        global_hi = 1.0
        for g in group_data:
            if not self._twist_error_ok(g.jac, g.dq_unit, g.target / g.magnitude, g.ee_row_counts):
                return VelocityResult(False, zero_velocities, 0.0, "requested twist cannot be followed")
            g_lo, g_hi = self._scale_interval_to_bounds(g.dq_unit * g.magnitude, g.v_low, g.v_high)
            global_lo = max(global_lo, g_lo)
            global_hi = min(global_hi, g_hi)

        scale_feasible = global_lo <= global_hi
        global_scale = global_hi if scale_feasible else 0.0

        if cfg.limit_mode == "qp" and (
            not scale_feasible or global_scale < 1e-6 or (prev_dq is not None and acc_cfg is not None)
        ):
            best = self._alpha_qp(group_data)
            if best is None:
                # If the joint solve misses a group's tolerance, retry at fixed scales.
                lo, hi = 0.0, 1.0
                for _ in range(12):
                    mid = 0.5 * (lo + hi)
                    candidate = self._bounded_qp(group_data, mid)
                    if candidate is None:
                        hi = mid
                    else:
                        lo = mid
                        best = mid, candidate
            if best is not None:
                alpha, velocities = best
                return VelocityResult(
                    True, base_velocities | velocities, alpha, "joint limits scaled the twist (qp)"
                )

        if not scale_feasible:
            safe_decel = base_velocities.copy()
            for g in group_data:
                safe_decel.update(zip(g.names, np.clip(0.0, g.v_low, g.v_high).tolist()))
            return VelocityResult(
                False,
                safe_decel,
                0.0,
                "acceleration/joint limits prevent following twist",
            )

        scaled_map = base_velocities.copy()
        for g in group_data:
            dq = np.clip(g.dq_unit * g.magnitude * global_scale, g.v_low, g.v_high)
            if global_scale > 0.0 and not self._twist_error_ok(
                g.jac, dq, global_scale * g.target, g.ee_row_counts
            ):
                safe_decel = base_velocities.copy()
                for grp in group_data:
                    safe_decel.update(zip(grp.names, np.clip(0.0, grp.v_low, grp.v_high).tolist()))
                return VelocityResult(
                    False,
                    safe_decel,
                    0.0,
                    "acceleration/joint limits prevent following twist",
                )
            if cfg.posture_gain > 0.0 or cfg.manipulability_gain > 0.0:
                # Secondary velocity can use only the remaining headroom.
                null_scale = self._scale_to_bounds(g.dq_null, g.v_low - dq, g.v_high - dq)
                dq = np.clip(dq + null_scale * g.dq_null, g.v_low, g.v_high)
            scaled_map.update(zip(g.names, dq.tolist()))
        return VelocityResult(
            True,
            scaled_map,
            global_scale,
            "joint limits scaled the twist" if global_scale < 1.0 else "twist followed",
        )

    def start_line(
        self,
        positions: Mapping[str, float],
        side: str,
        direction: Vector,
        *,
        frame: str = "base",
    ) -> StraightLine:
        """Capture a straight-line reference passing through the measured TCP."""
        dir_vec = validate_vector3(direction, "direction")
        magnitude = float(np.max(np.abs(dir_vec)))
        if magnitude == 0.0 or frame not in ("base", "tool"):
            raise ValueError("line needs a nonzero direction in base or tool axes")
        dir_vec = dir_vec / magnitude
        dir_vec = dir_vec / float(np.linalg.norm(dir_vec))
        pose = self._tcp_in_base(positions, side)
        if frame == "tool":
            dir_vec = pose.rotation @ dir_vec
        return StraightLine(
            side,
            tuple(float(x) for x in pose.translation),
            tuple(float(x) for x in dir_vec),
            tuple(tuple(float(x) for x in row) for row in pose.rotation),
        )

    def line_twist(
        self,
        positions: Mapping[str, float],
        line: StraightLine,
        speed_m_s: float,
    ) -> Twist:
        """Generate a base-frame twist with configurable lateral and orientation feedback."""
        if not isinstance(line, StraightLine):
            raise ValueError("line must be a StraightLine created by start_line")
        if not math.isfinite(speed_m_s) or speed_m_s < 0.0:
            raise ValueError("line speed must be finite and nonnegative")

        pose = self._tcp_in_base(positions, line.side)
        cfg = self.line_config
        if speed_m_s == 0.0 and not cfg.hold_when_stopped:
            return Twist()

        direction = validate_vector3(line.direction, "line.direction")
        dir_norm = float(np.linalg.norm(direction))
        if dir_norm <= 1e-12:
            raise ValueError("line.direction must be non-zero")
        direction = direction / dir_norm

        displacement = pose.translation - np.asarray(line.origin, dtype=float)
        lateral = displacement - direction * float(np.dot(direction, displacement))
        correction = -cfg.lateral_gain * lateral
        correction_norm = float(np.linalg.norm(correction))
        max_lat = (
            cfg.max_lateral_speed_m_s
            if speed_m_s == 0.0
            else cfg.max_lateral_ratio * speed_m_s
        )
        if correction_norm > max_lat and correction_norm > 0.0:
            correction *= max_lat / correction_norm

        angular = cfg.orientation_gain * pin.log3(
            np.asarray(line.orientation, dtype=float) @ pose.rotation.T
        )
        angular_norm = float(np.linalg.norm(angular))
        if angular_norm > cfg.max_angular_speed_rad_s and angular_norm > 0.0:
            angular *= cfg.max_angular_speed_rad_s / angular_norm

        return Twist(
            tuple(float(x) for x in (speed_m_s * direction + correction)),
            tuple(float(x) for x in angular),
        )
