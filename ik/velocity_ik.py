"""General-purpose differential / velocity IK with SVD adaptive damping and bounded QP."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import threading

import numpy as np
import pinocchio as pin
from scipy.optimize import lsq_linear

from .config import LineTrackingConfig, RobotConfig, VelocityIKConfig
from .kinematics import RobotKinematics
from .types import StraightLine, Twist, Vector, VelocityResult, validate_vector3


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
            full = self.kinematics.full_model
            base_id = full.getFrameId(robot_config.base_frame, pin.FrameType.BODY)
            if base_id >= full.nframes:
                base_id = full.getFrameId(robot_config.base_frame)
            if full.frames[base_id].parentJoint != 0:
                raise ValueError(f"{robot_config.base_frame} must be fixed to the model origin")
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
            self._full_base_id = int(base_id)
            self._full_ee_ids = {
                ee.name: self._resolve_full_ee_id(ee.frame_name)
                for ee in robot_config.end_effectors
            }
            self._full_tl = threading.local()
        else:
            self.required_joint_names = self.kinematics.active_joint_names

    def _resolve_full_ee_id(self, frame_name: str) -> int:
        full = self.kinematics.full_model
        fid = full.getFrameId(frame_name, pin.FrameType.BODY)
        if fid >= full.nframes:
            fid = full.getFrameId(frame_name)
        if fid >= full.nframes:
            raise ValueError(f"the URDF is missing the link/frame {frame_name}")
        return int(fid)

    def _get_full_data(self) -> pin.Data:
        data = getattr(self._full_tl, "data", None)
        if data is None:
            data = self.kinematics.full_model.createData()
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
                [q_full[self.kinematics.full_model.joints[self._full_joint_ids[n]].idx_q]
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
            full = self.kinematics.full_model
            data = self._get_full_data()
            pin.framesForwardKinematics(full, data, q_full)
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
        target: np.ndarray,
        q_sub: np.ndarray | None = None,
        q_nom_sub: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve J dq = target with smooth SVD adaptive damping near singularities."""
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
        dq = vt.T @ (damped_inv * (u.T @ target))

        if cfg.posture_gain > 0.0 and q_sub is not None and q_nom_sub is not None:
            # Project posture drift strictly into the nullspace.
            proj = vt.T @ ((s * damped_inv)[:, None] * vt)
            dq_sec = cfg.posture_gain * (q_nom_sub - q_sub)
            dq = dq + (np.eye(len(dq)) - proj) @ dq_sec
        return dq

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
        allowed = self.velocity_config.max_relative_twist_error * np.linalg.norm(requested, axis=1) + 1e-12
        return bool(np.isfinite(errors).all() and np.all(errors <= allowed))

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
            model = self.kinematics.full_model
            data = self._get_full_data()
            pin.computeJointJacobians(model, data, q_full)
            pin.updateFramePlacements(model, data)
            base_id = self._full_base_id
            ee_id_map = self._full_ee_ids
            q_vec = q_full
            lower_all = self._full_lower
            upper_all = self._full_upper
            vel_lim_all = np.asarray(model.velocityLimit, dtype=float)
            q_idx_of = lambda jn: int(model.joints[self._full_joint_ids[jn]].idx_q)
            v_idx_of = lambda jn: int(model.joints[self._full_joint_ids[jn]].idx_v)
            nom_of = lambda jn: float(self.kinematics.nominal_q[self.kinematics.joint_q_indices[jn]])
        else:
            model = self.kinematics.model
            data = self.kinematics.get_data()
            pin.computeJointJacobians(model, data, q_red)
            pin.updateFramePlacements(model, data)
            base_id = self.kinematics.base_frame_id
            ee_id_map = self.kinematics.ee_frame_ids
            q_vec = q_red
            lower_all = self.kinematics.lower_limits
            upper_all = self.kinematics.upper_limits
            vel_lim_all = self.kinematics.velocity_limits
            q_idx_of = lambda jn: self.kinematics.joint_q_indices[jn]
            v_idx_of = lambda jn: self.kinematics.joint_v_indices[jn]
            nom_of = lambda jn: float(self.kinematics.nominal_q[self.kinematics.joint_q_indices[jn]])

        command_map = dict(commands)
        cfg = self.velocity_config

        # Build per-independent-group Jacobians and solve each group cleanly.
        group_data: list[
            tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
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
                axes_id = base_id if twist.frame == "base" else tcp_id
                axes_from_world = data.oMf[axes_id].rotation.T
                jac_w = np.asarray(
                    pin.getFrameJacobian(model, data, tcp_id, pin.LOCAL_WORLD_ALIGNED),
                    dtype=float,
                )
                rows.append(axes_from_world @ jac_w[:3, v_idx])
                rows.append(w_ang * (axes_from_world @ jac_w[3:, v_idx]))
                target_parts.append(desired_by_ee[name])

            jac = np.vstack(rows)
            if not np.isfinite(jac).all():
                return VelocityResult(False, zero_velocities, 0.0, "nonfinite Jacobian")
            target = np.concatenate(target_parts)
            v_low, v_high = self._compute_group_bounds(
                q_vec[q_idx], lower_all[q_idx], upper_all[q_idx], vel_lim_all[v_idx]
            )
            q_nom_sub = np.array([nom_of(jn) for jn in g_joints], dtype=float)
            group_data.append((g_joints, jac, target, v_low, v_high, q_vec[q_idx], q_nom_sub))

        # Mode 1: Bounded QP mode — uses redundant DOFs to track full twist around joint limits!
        if cfg.limit_mode == "qp":
            qp_solutions: dict[str, float] = {}
            all_full_speed_ok = True
            for g_joints, jac, target, v_low, v_high, q_sub, q_nom_sub in group_data:
                t_mag = float(np.max(np.abs(target)))
                if t_mag == 0.0:
                    for jn in g_joints:
                        qp_solutions[jn] = 0.0
                    continue

                j_norm = float(np.linalg.norm(jac))
                lam = cfg.min_damping * max(1.0, j_norm)
                n_dof = len(g_joints)
                a_aug = np.vstack((jac, lam * np.eye(n_dof)))
                b_aug = np.concatenate(
                    (target, lam * cfg.posture_gain * (q_nom_sub - q_sub))
                )
                res = lsq_linear(a_aug, b_aug, bounds=(v_low, v_high), lsmr_tol="auto")
                if not res.success or not np.isfinite(res.x).all():
                    all_full_speed_ok = False
                    break
                if not self._twist_error_ok(jac, res.x, target):
                    all_full_speed_ok = False
                    break
                for jn, val in zip(g_joints, res.x.tolist()):
                    qp_solutions[jn] = val

            if all_full_speed_ok:
                ordered_out = {jn: qp_solutions[jn] for jn in ordered_joint_names}
                return VelocityResult(True, ordered_out, 1.0, "twist followed")

        # Mode 2 (or QP saturated fallback): decoupled SVD-DLS + synchronized uniform scaling.
        raw_vel_by_group: list[tuple[list[str], np.ndarray, np.ndarray, np.ndarray]] = []
        global_scale = 1.0
        for g_joints, jac, target, v_low, v_high, q_sub, q_nom_sub in group_data:
            t_mag = float(np.max(np.abs(target)))
            if t_mag == 0.0:
                raw_vel_by_group.append((g_joints, np.zeros(len(g_joints)), v_low, v_high))
                continue

            target_unit = target / t_mag
            try:
                dq_unit = self._svd_damped_solve(jac, target_unit, q_sub, q_nom_sub)
            except np.linalg.LinAlgError:
                return VelocityResult(False, zero_velocities, 0.0, "velocity IK solve failed")

            if not self._twist_error_ok(jac, dq_unit, target_unit):
                return VelocityResult(False, zero_velocities, 0.0, "requested twist cannot be followed")

            dq_full = dq_unit * t_mag
            bound = np.where(dq_full >= 0.0, v_high, -v_low)
            moving = dq_full != 0.0
            with np.errstate(over="ignore", divide="ignore"):
                group_scale = float(np.min(bound[moving] / np.abs(dq_full[moving]), initial=np.inf))
            global_scale = min(global_scale, group_scale)
            raw_vel_by_group.append((g_joints, dq_full, v_low, v_high))

        # In QP mode, if unconstrained direction hit a 0-margin bound (global_scale == 0),
        # try a binary search on alpha in (0, 1] using bounded QP so redundant DOFs can still move!
        if cfg.limit_mode == "qp" and global_scale < 1e-6:
            alpha_lo, alpha_hi = 0.0, 1.0
            best_alpha = 0.0
            best_sol: dict[str, float] | None = None
            for _ in range(12):
                alpha_mid = 0.5 * (alpha_lo + alpha_hi)
                cand: dict[str, float] = {}
                ok_mid = True
                for g_joints, jac, target, v_low, v_high, q_sub, q_nom_sub in group_data:
                    scaled_t = alpha_mid * target
                    if float(np.max(np.abs(scaled_t))) == 0.0:
                        for jn in g_joints:
                            cand[jn] = 0.0
                        continue
                    j_norm = float(np.linalg.norm(jac))
                    lam = cfg.min_damping * max(1.0, j_norm)
                    a_aug = np.vstack((jac, lam * np.eye(len(g_joints))))
                    b_aug = np.concatenate(
                        (scaled_t, lam * cfg.posture_gain * (q_nom_sub - q_sub))
                    )
                    res = lsq_linear(a_aug, b_aug, bounds=(v_low, v_high), lsmr_tol="auto")
                    if not res.success or not self._twist_error_ok(jac, res.x, scaled_t):
                        ok_mid = False
                        break
                    for jn, val in zip(g_joints, res.x.tolist()):
                        cand[jn] = val
                if ok_mid:
                    best_alpha = alpha_mid
                    best_sol = cand
                    alpha_lo = alpha_mid
                else:
                    alpha_hi = alpha_mid
            if best_sol is not None and best_alpha > 0.0:
                ordered_out = {jn: best_sol[jn] for jn in ordered_joint_names}
                return VelocityResult(
                    True, ordered_out, best_alpha, "joint limits scaled the twist (qp)"
                )

        scaled_map: dict[str, float] = {}
        for g_joints, dq_full, _, _ in raw_vel_by_group:
            for jn, val in zip(g_joints, (dq_full * global_scale).tolist()):
                scaled_map[jn] = val
        ordered_out = {jn: scaled_map[jn] for jn in ordered_joint_names}
        limited = global_scale < 1.0
        return VelocityResult(
            True,
            ordered_out,
            global_scale,
            "joint limits scaled the twist" if limited else "twist followed",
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
