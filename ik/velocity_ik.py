"""General-purpose differential / velocity IK with SVD adaptive damping and bounded QP."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import threading

import numpy as np
import pinocchio as pin
from scipy.optimize import lsq_linear

from .config import LineTrackingConfig, RobotConfig, VelocityIKConfig
from .kinematics import RobotKinematics
from .types import StraightLine, Twist, Vector, VelocityResult, validate_vector3


@dataclass(frozen=True)
class _VelocityGroup:
    names: list[str]
    jac: np.ndarray
    target: np.ndarray
    v_low: np.ndarray
    v_high: np.ndarray
    magnitude: float
    dq_unit: np.ndarray
    dq_null: np.ndarray
    damping: float


class GeneralVelocityIK:
    """Map measured joint positions and desired TCP twists to safe joint velocities.

    Improvements over the original fixed-Leju velocity solver:
    - Driven by ``RobotConfig``: supports arbitrary single-arm, dual-arm, or
      waist-coupled fixed-base URDF robots without hardcoded joint/link names.
    - Reuses thread-local ``pin.Data`` instead of allocating on every control tick.
    - Solves decoupled kinematic chains independently so one arm's Jacobian norm
      never inflates the other arm's damping, while still sharing a synchronized
      task scaling factor across commanded end-effectors.
    - Smooth SVD adaptive damping near singularities.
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
            self._full_tl = threading.local()
        else:
            self.required_joint_names = self.kinematics.active_joint_names

    def _get_full_data(self) -> pin.Data:
        data = getattr(self._full_tl, "data", None)
        if data is None:
            data = self._full_model.createData()
            self._full_tl.data = data
        return data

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
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Reuse one SVD for the unit task, true null velocity and worst-axis QP damping."""
        cfg = self.velocity_config
        u, s, vt = np.linalg.svd(jacobian, full_matrices=False)
        j_norm = float(s[0]) if len(s) > 0 else 0.0
        lam_min = cfg.min_damping * max(1.0, j_norm)
        lam_max = max(lam_min, cfg.max_damping * max(1.0, j_norm))

        if cfg.singularity_threshold > 0.0:
            ratio = np.minimum(s / cfg.singularity_threshold, 1.0)
            lam_sq = lam_min * lam_min + (1.0 - ratio * ratio) * (lam_max * lam_max - lam_min * lam_min)
        else:
            lam_sq = np.full_like(s, lam_min * lam_min)

        damped_inv = s / (s * s + lam_sq)
        dq_unit = vt.T @ (damped_inv * (u.T @ target_unit))
        dq_null = np.zeros_like(dq_unit)
        if posture is not None:
            # A damped pseudoinverse would leak posture motion into the Cartesian task.
            rank_tol = np.finfo(float).eps * max(jacobian.shape) * j_norm
            row_space = vt[s > rank_tol]
            if len(row_space) < len(posture):
                dq_null = posture - row_space.T @ (row_space @ posture)
        return dq_unit, dq_null, math.sqrt(lam_sq[-1]) if s.size else lam_max

    @staticmethod
    def _scale_to_bounds(dq: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
        """Largest factor in [0, 1] fitting a velocity into available headroom."""
        bound = np.where(dq >= 0.0, high, -low)
        moving = dq != 0.0
        with np.errstate(over="ignore", divide="ignore"):
            return float(np.min(bound[moving] / np.abs(dq[moving]), initial=1.0))

    def _compute_group_bounds(
        self,
        q_sub: np.ndarray,
        lower_sub: np.ndarray,
        upper_sub: np.ndarray,
        vel_limit_sub: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.velocity_config
        v_cap = vel_limit_sub * cfg.joint_velocity_scale
        dist_upper = np.maximum(0.0, upper_sub - q_sub)
        dist_lower = np.maximum(0.0, q_sub - lower_sub)
        v_high = np.minimum(v_cap, dist_upper / cfg.horizon_s)
        v_low = -np.minimum(v_cap, dist_lower / cfg.horizon_s)
        return v_low, v_high

    def _twist_error_ok(
        self,
        jacobian: np.ndarray,
        velocity: np.ndarray,
        target: np.ndarray,
    ) -> bool:
        achieved = (jacobian @ velocity).reshape(-1, 6)
        requested = target.reshape(-1, 6)
        errors = np.linalg.norm(achieved - requested, axis=1)
        ee_norms = np.linalg.norm(requested, axis=1)
        group_ref = float(np.max(ee_norms)) if ee_norms.size else 0.0
        ref_norms = np.where(ee_norms > 0.0, ee_norms, 0.1 * group_ref)
        allowed = self.velocity_config.max_relative_twist_error * ref_norms + 1e-12
        return bool(np.isfinite(errors).all() and np.all(errors <= allowed))

    def _bounded_qp(
        self,
        groups: Sequence[_VelocityGroup],
        scale: float,
    ) -> dict[str, float] | None:
        """Track a prescribed common scale, allowing redundant joints to redistribute motion."""
        velocities: dict[str, float] = {}
        for g in groups:
            target = scale * g.target
            a_aug = np.vstack((g.jac, g.damping * np.eye(len(g.names))))
            b_aug = np.concatenate((target, g.damping * g.dq_null))
            res = lsq_linear(a_aug, b_aug, bounds=(g.v_low, g.v_high), lsmr_tol="auto")
            if not res.success or not np.isfinite(res.x).all():
                return None
            if not self._twist_error_ok(g.jac, res.x, target):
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
            a[regularizer, dofs] = g.damping * np.eye(len(g.names))
            b[regularizer] = g.damping * g.dq_null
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
            if not self._twist_error_ok(g.jac, dq, alpha * g.target):
                return None
            velocities.update(zip(g.names, dq.tolist()))
            col += len(g.names)
        return alpha, velocities

    def solve(
        self,
        positions: Mapping[str, float],
        twists: Mapping[str, Twist],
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

        # Preserve deterministic ordering of output joints across commanded EEs.
        ordered_joint_names: list[str] = []
        seen_joints: set[str] = set()
        for ee_name, _ in commands:
            for jn in self.kinematics.ee_joint_names[ee_name]:
                if jn not in seen_joints:
                    seen_joints.add(jn)
                    ordered_joint_names.append(jn)
        zero_velocities = dict.fromkeys(ordered_joint_names, 0.0)

        w_ang = self.velocity_config.angular_weight_m
        desired_by_ee: dict[str, np.ndarray] = {}
        max_mag = 0.0
        for ee_name, twist in commands:
            lin = validate_vector3(twist.linear_m_s, "linear_m_s")
            ang = w_ang * validate_vector3(twist.angular_rad_s, "angular_rad_s")
            vec = np.concatenate((lin, ang))
            desired_by_ee[ee_name] = vec
            max_mag = max(max_mag, float(np.max(np.abs(vec))))

        if max_mag == 0.0:
            return VelocityResult(True, zero_velocities, 1.0, "zero twist")

        # Compute forward kinematics and Jacobians once using reusable thread-local Data.
        if self._require_full and q_full is not None:
            model = self._full_model
            data = self._get_full_data()
            pin.computeJointJacobians(model, data, q_full)
            pin.updateFramePlacements(model, data)
            base_id = self._full_base_id
            base_is_moving = self._full_base_is_moving
            ee_id_map = self._full_ee_ids
            q_vec = q_full
            lower_all = self._full_lower
            upper_all = self._full_upper
            vel_lim_all = np.asarray(model.velocityLimit, dtype=float)
            q_idx_of = lambda jn: int(model.joints[self._full_joint_ids[jn]].idx_q)
            v_idx_of = lambda jn: int(model.joints[self._full_joint_ids[jn]].idx_v)
        else:
            model = self.kinematics.model
            data = self.kinematics.get_data()
            pin.computeJointJacobians(model, data, q_red)
            pin.updateFramePlacements(model, data)
            base_id = self.kinematics.base_frame_id
            base_is_moving = self.kinematics._base_is_moving
            ee_id_map = self.kinematics.ee_frame_ids
            q_vec = q_red
            lower_all = self.kinematics.lower_limits
            upper_all = self.kinematics.upper_limits
            vel_lim_all = self.kinematics.velocity_limits
            q_idx_of = lambda jn: self.kinematics.joint_q_indices[jn]
            v_idx_of = lambda jn: self.kinematics.joint_v_indices[jn]

        command_map = dict(commands)
        cfg = self.velocity_config

        group_data: list[_VelocityGroup] = []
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
            for name in group_ees:
                twist = command_map[name]
                tcp_id = ee_id_map[name]
                jac_ee = self.kinematics._relative_jacobian(
                    model, data, base_id, tcp_id, v_idx,
                    base_is_moving=base_is_moving, tool_axes=twist.frame == "tool",
                )
                jac_ee[3:] *= w_ang
                rows.append(jac_ee)
                target_parts.append(desired_by_ee[name])

            jac = np.vstack(rows)
            if not np.isfinite(jac).all():
                return VelocityResult(False, zero_velocities, 0.0, "nonfinite Jacobian")
            target = np.concatenate(target_parts)
            t_mag = float(np.max(np.abs(target)))
            if t_mag == 0.0:
                # Entirely idle independent groups keep their zero velocities.
                continue
            v_low, v_high = self._compute_group_bounds(
                q_vec[q_idx], lower_all[q_idx], upper_all[q_idx], vel_lim_all[v_idx]
            )
            posture = None
            if cfg.posture_gain > 0.0:
                nominal_idx = [self.kinematics.joint_q_indices[jn] for jn in g_joints]
                posture = cfg.posture_gain * (self.kinematics.nominal_q[nominal_idx] - q_vec[q_idx])
            try:
                dq_unit, dq_null, damping = self._svd_damped_solve(jac, target / t_mag, posture)
            except np.linalg.LinAlgError:
                return VelocityResult(False, zero_velocities, 0.0, "velocity IK solve failed")
            group_data.append(
                _VelocityGroup(g_joints, jac, target, v_low, v_high, t_mag, dq_unit, dq_null, damping)
            )

        if cfg.limit_mode == "qp":
            full = self._bounded_qp(group_data, 1.0)
            if full is not None:
                return VelocityResult(True, zero_velocities | full, 1.0, "twist followed")

        # Only primary Cartesian motion determines the common scale.
        global_scale = 1.0
        for g in group_data:
            if not self._twist_error_ok(g.jac, g.dq_unit, g.target / g.magnitude):
                return VelocityResult(False, zero_velocities, 0.0, "requested twist cannot be followed")
            group_scale = self._scale_to_bounds(g.dq_unit * g.magnitude, g.v_low, g.v_high)
            global_scale = min(global_scale, group_scale)

        if cfg.limit_mode == "qp" and global_scale < 1e-6:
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
                    True, zero_velocities | velocities, alpha, "joint limits scaled the twist (qp)"
                )

        scaled_map = zero_velocities.copy()
        for g in group_data:
            dq = g.dq_unit * g.magnitude * global_scale
            if cfg.posture_gain > 0.0:
                # Posture is already a velocity. It can use only the remaining headroom.
                dq = np.clip(dq, g.v_low, g.v_high)
                null_scale = self._scale_to_bounds(g.dq_null, g.v_low - dq, g.v_high - dq)
                dq += null_scale * g.dq_null
            scaled_map.update(zip(g.names, np.clip(dq, g.v_low, g.v_high).tolist()))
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
