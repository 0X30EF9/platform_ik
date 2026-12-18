"""Tianyi TY2 IK: fast analytical-Jacobian LM with nullspace limit avoidance and dynamic torso.

This module performs numerical computation only. It does not import ROS or send
joint commands. Targets are TCP poses in base_footprint; palm compensation and
collision / trajectory validation remain the caller's responsibility.
"""

import hashlib
import math
import os
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin


VERSION = "tianyi-lm-3.1.0"
ARM_JOINTS = {
    side: [f"{part}_{suffix}_joint" for part in (
        "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch",
        "elbow_yaw", "wrist_pitch", "wrist_roll")]
    for side, suffix in (("left", "l"), ("right", "r"))
}
TORSO_JOINTS = (
    "first_leg_pitch_joint", "second_leg_pitch_joint",
    "waist_pitch_joint", "waist_yaw_joint",
)
MAX_POSITION_TOLERANCE = 0.05
MAX_ORIENTATION_TOLERANCE = 0.5
SEED_LIMIT_CLAMP_TOL = 0.05

# Well-conditioned reference postures for multi-start fallback.
_HOME_SEEDS = {
    "left": np.array([0.0, 1.18, 0.0, -1.3, 0.0, -0.13, 0.18], dtype=float),
    "right": np.array([0.0, -1.18, 0.0, -1.3, 0.0, -0.13, 0.18], dtype=float),
}
_GRASP_SEEDS = {
    "left": np.array([-0.54, 0.858, -1.5, -1.464, -2.213, 0.776, -0.810], dtype=float),
    "right": np.array([-0.54, -0.858, 1.5, -1.463, 2.212, 0.780, 0.810], dtype=float),
}


def _finite_vector(values, size, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must contain {size} numbers")
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size != size or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain {size} finite numbers")
    return array


def _tolerance(value, maximum, name):
    value = float(value)
    if not math.isfinite(value) or not 0 < value <= maximum:
        raise ValueError(f"{name} must be finite and in (0, {maximum}]")
    return value


def pose_to_matrix(position, orientation):
    """Validate xyz / xyzw and normalize the quaternion before constructing R."""
    p = _finite_vector([position[k] for k in ("x", "y", "z")], 3, "position")
    quat = _finite_vector([orientation[k] for k in ("x", "y", "z", "w")], 4,
                          "orientation")
    scale = float(np.max(np.abs(quat)))
    if scale < 1e-12:
        raise ValueError("orientation quaternion has zero norm")
    quat = quat / scale
    quat = quat / np.linalg.norm(quat)
    result = np.eye(4)
    result[:3, :3] = pin.Quaternion(quat[3], *quat[:3]).matrix()
    result[:3, 3] = p
    return result


class TianxingArmIK:
    """Optimize seven arm joints with four measured torso parameters via analytical LM.

    Key upgrades over v2.0.0:
    - Uses Pinocchio analytical geometric Jacobians with active-set bound projection
      and nullspace limit-margin repulsion (~0.5-2 ms per seed, no IPOPT CPU-time
      false failures).
    - Preserves actual measured torso angles as fixed FK parameters even if a torso
      joint slightly exceeds command bounds due to gravity/tracking error.
    - Runs fast deterministic multi-start fallback + nullspace margin polishing when
      the initial seed gets stuck or lands too close to a joint limit (< 0.10 rad).
    """

    def __init__(self, side, urdf_path=None, max_iter=80, tol=1e-6,
                 outer_steps=12, desired_margin=0.10):
        if side not in ARM_JOINTS:
            raise ValueError("side must be left or right")
        self.side = side
        self.urdf_path = os.path.abspath(urdf_path or os.path.join(
            os.path.dirname(__file__), "tianxing.urdf"))
        with open(self.urdf_path, "rb") as stream:
            model_bytes = stream.read()
        self.model_sha256 = hashlib.sha256(model_bytes).hexdigest()
        xml = ET.fromstring(model_bytes)
        child_links = {j.find("child").attrib["link"] for j in xml.findall("joint")}
        roots = {link.attrib["name"] for link in xml.findall("link")} - child_links
        if roots != {"base_footprint"}:
            raise ValueError(f"URDF must be rooted at base_footprint, got {roots}")
        self.full_model = pin.buildModelFromUrdf(self.urdf_path)
        self.model = self.full_model
        self.neutral = pin.neutral(self.model)
        self.q_joint_names = list(ARM_JOINTS[side])
        self.arm_indices = self._joint_indices(self.q_joint_names)
        self.arm_v_indices = self._joint_v_indices(self.q_joint_names)
        self.torso_indices = self._joint_indices(TORSO_JOINTS)
        self.nq = len(self.arm_indices)
        if self.nq != 7 or len(set(self.arm_indices + self.torso_indices)) != 11:
            raise ValueError("model must contain seven independent arm joints and four torso joints")
        self.frame_id = self.model.getFrameId(f"{side}_tcp_link")
        if self.frame_id >= len(self.model.frames):
            raise ValueError(f"missing actual {side}_tcp_link frame")
        ancestor = self.model.frames[self.frame_id].parentJoint
        chain = set()
        while ancestor:
            chain.add(self.model.names[ancestor])
            ancestor = self.model.parents[ancestor]
        if chain != set(self.q_joint_names) | set(TORSO_JOINTS):
            raise ValueError(f"unexpected TCP ancestor joints: {sorted(chain)}")
        self.lower = np.asarray(self.model.lowerPositionLimit, dtype=float)[self.arm_indices].copy()
        self.upper = np.asarray(self.model.upperPositionLimit, dtype=float)[self.arm_indices].copy()
        if not (np.all(np.isfinite(self.lower)) and np.all(np.isfinite(self.upper))
                and np.all(self.upper > self.lower)):
            raise ValueError("arm joint limits must be finite and ordered")
        self.mid = 0.5 * (self.lower + self.upper)
        self.span = self.upper - self.lower
        self.max_iter = max(20, min(200, int(max_iter)))
        self.max_restarts = max(2, min(16, int(outer_steps)))
        self.desired_margin = float(desired_margin)
        self.abduct_sign = 1.0 if side == "left" else -1.0
        self._tl = threading.local()

        # Precompute deterministic interior restart seeds for this arm.
        rng = np.random.default_rng(20261210 if side == "left" else 20261211)
        self._extra_seeds = [
            np.clip(_HOME_SEEDS[side], self.lower, self.upper),
            np.clip(_GRASP_SEEDS[side], self.lower, self.upper),
            self.mid.copy(),
        ]
        # Add elbow-flipped grasp seed and interior random seeds.
        alt_grasp = _GRASP_SEEDS[side].copy()
        alt_grasp[2] = -alt_grasp[2] * 0.5
        alt_grasp[4] = -alt_grasp[4] * 0.3
        self._extra_seeds.append(np.clip(alt_grasp, self.lower, self.upper))
        for _ in range(max(0, self.max_restarts - len(self._extra_seeds))):
            self._extra_seeds.append(self.lower + rng.uniform(0.15, 0.85, 7) * self.span)

        # Precompute abducted / torso-clearing seeds covering distinct elbow swivel branches.
        s = self.abduct_sign
        self._diversity_seeds = [
            np.clip(np.array([sp, s * sr, s * sy, ep, s * ey, wp, 0.0], dtype=float), self.lower, self.upper)
            for sp, sr, sy, ep, ey, wp in (
                (-0.40, 0.65, 0.40, -1.25, 0.60, 0.15),
                (-0.60, 0.95, 0.90, -1.40, 1.20, 0.35),
                (-0.30, 1.30, -0.50, -1.15, -0.80, 0.00),
                (-0.85, 1.55, 1.20, -1.55, 1.50, 0.40),
                (0.20, 0.85, -0.90, -1.35, -1.10, -0.20),
                (-0.70, 1.15, 0.00, -0.85, 0.00, 0.25),
                (-0.20, 1.80, 0.60, -1.20, 0.80, 0.00),
                (-1.10, 0.75, -0.40, -1.45, -0.50, 0.30),
            )
        ]

    def _get_data(self):
        data = getattr(self._tl, "data", None)
        if data is None:
            data = self.model.createData()
            self._tl.data = data
        return data

    def _joint_indices(self, names):
        indices = []
        for name in names:
            jid = self.model.getJointId(name)
            if jid == 0 or jid >= self.model.njoints:
                raise ValueError(f"required joint missing: {name}")
            joint = self.model.joints[jid]
            if joint.nq != 1 or joint.nv != 1:
                raise ValueError(f"joint must be scalar revolute: {name}")
            indices.append(int(joint.idx_q))
        return indices

    def _joint_v_indices(self, names):
        return [int(self.model.joints[self.model.getJointId(name)].idx_v) for name in names]

    def _torso_values(self, torso):
        """Measured FK parameters, not commanded or optimized joint values."""
        if not isinstance(torso, dict) or set(torso) != set(TORSO_JOINTS):
            raise ValueError(f"torso must contain exactly {list(TORSO_JOINTS)}")
        return _finite_vector([torso[name] for name in TORSO_JOINTS], 4, "torso")

    def _torso_command_limit_violations(self, values):
        lower = self.model.lowerPositionLimit[self.torso_indices]
        upper = self.model.upperPositionLimit[self.torso_indices]
        return [
            {"joint": name, "measured": float(value), "lower": float(lo),
             "upper": float(hi), "outside_by": float(max(lo - value, value - hi, 0.0)),
             "role": "fixed_measured_fk_parameter"}
            for name, value, lo, hi in zip(TORSO_JOINTS, values, lower, upper)
            if value < lo - 1e-6 or value > hi + 1e-6
        ]

    def forward(self, arm_positions, torso):
        """Offline FK helper; result is an actual TCP 4x4 matrix in base_footprint."""
        arm = _finite_vector(arm_positions, 7, "arm_positions")
        return self._forward(arm, self._torso_values(torso))

    def _forward(self, arm, torso_values):
        full_q = self.neutral.copy()
        full_q[self.arm_indices] = arm
        full_q[self.torso_indices] = torso_values
        data = self._get_data()
        pin.framesForwardKinematics(self.model, data, full_q)
        return data.oMf[self.frame_id].homogeneous.copy()

    def _limit_margin(self, q):
        return float(np.min(np.minimum(q - self.lower, self.upper - q)))

    def _abduction_angle(self, q):
        """Positive when upper arm is abducted outward away from torso (waist_yaw_link)."""
        return float(self.abduct_sign * q[1])

    def _limit_repulsion_gradient(self, q, anchor, prefer_margin=False, avoid_torso=False):
        """Secondary nullspace gradient pushing away from joint limits, torso collision zone, and toward anchor."""
        # Barrier repulsion active whenever a joint is within 0.35 rad of either bound.
        d_lo = np.maximum(q - self.lower, 1e-4)
        d_hi = np.maximum(self.upper - q, 1e-4)
        zone = 0.35
        rep = np.zeros(7, dtype=float)
        mask_lo = d_lo < zone
        mask_hi = d_hi < zone
        rep[mask_lo] += (zone - d_lo[mask_lo]) / np.maximum(d_lo[mask_lo], 0.03)
        rep[mask_hi] -= (zone - d_hi[mask_hi]) / np.maximum(d_hi[mask_hi], 0.03)

        # Torso-clearance abduction repulsion: keep shoulder_yaw_*_link away from waist_yaw_link.
        abd = self._abduction_angle(q)
        if avoid_torso:
            if abd < 0.85:
                rep[1] += self.abduct_sign * 2.8 * (0.85 - abd)
        elif abd < 0.32:
            rep[1] += self.abduct_sign * 0.8 * (0.32 - abd) / max(0.08, abd + 0.30)

        if prefer_margin:
            return 0.25 * rep + 0.05 * (self.mid - q) + 0.02 * (anchor - q)
        return 0.08 * rep + 0.04 * (anchor - q)

    def _eval_pose_and_jac(self, q_arm, full_q_buf, target_pos, target_rot, need_jac):
        full_q_buf[self.arm_indices] = q_arm
        data = self._get_data()
        if need_jac:
            pin.computeJointJacobians(self.model, data, full_q_buf)
            pin.updateFramePlacements(self.model, data)
        else:
            pin.framesForwardKinematics(self.model, data, full_q_buf)
        pose = data.oMf[self.frame_id]
        e_p = target_pos - pose.translation
        e_r = pin.log3(target_rot @ pose.rotation.T)
        p_err = float(np.linalg.norm(e_p))
        r_err = float(np.linalg.norm(e_r))
        # Weighted residual matching 100*||e_p||^2 + 10*||e_r||^2
        r_vec = np.empty(6, dtype=float)
        r_vec[:3] = 10.0 * e_p
        r_vec[3:] = 3.1622776601683795 * e_r
        cost = float(r_vec @ r_vec)
        if not need_jac:
            return r_vec, None, p_err, r_err, cost
        jac_full = np.asarray(
            pin.getFrameJacobian(self.model, data, self.frame_id, pin.LOCAL_WORLD_ALIGNED),
            dtype=float,
        )
        jac = np.empty((6, 7), dtype=float)
        jac[:3, :] = 10.0 * jac_full[:3, self.arm_v_indices]
        jac[3:, :] = 3.1622776601683795 * jac_full[3:, self.arm_v_indices]
        return r_vec, jac, p_err, r_err, cost

    def _run_lm_seed(self, seed_q, anchor_q, torso_values, target_pos, target_rot,
                     pos_tol, ori_tol, prefer_margin=False, avoid_torso=False):
        full_q = self.neutral.copy()
        full_q[self.torso_indices] = torso_values
        q = np.clip(seed_q, self.lower, self.upper)
        lam = 1e-3
        eye7 = np.eye(7, dtype=float)

        r_vec, jac, p_err, r_err, cost = self._eval_pose_and_jac(
            q, full_q, target_pos, target_rot, need_jac=True
        )
        iters = 0
        for iters in range(1, self.max_iter + 1):
            if p_err <= pos_tol and r_err <= ori_tol:
                break
            jt_j = jac.T @ jac
            jt_r = jac.T @ r_vec
            sec = self._limit_repulsion_gradient(
                q, anchor_q, prefer_margin=prefer_margin, avoid_torso=avoid_torso
            )

            accepted = False
            while lam <= 1e2:
                h_mat = jt_j + lam * eye7
                try:
                    dq_task = np.linalg.solve(h_mat, jt_r)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue

                blocked = ((q <= self.lower + 1e-9) & (dq_task < 0.0)) | (
                    (q >= self.upper - 1e-9) & (dq_task > 0.0)
                )
                if np.any(blocked) and not np.all(blocked):
                    free = ~blocked
                    try:
                        dq_free = np.linalg.solve(h_mat[np.ix_(free, free)], jt_r[free])
                        dq_task = np.zeros(7, dtype=float)
                        dq_task[free] = dq_free
                    except np.linalg.LinAlgError:
                        pass

                # Try task + nullspace repulsion first.
                try:
                    null_proj = eye7 - np.linalg.solve(h_mat, jt_j)
                    dq_null = null_proj @ sec
                    n_norm = float(np.linalg.norm(dq_null))
                    if n_norm > 0.15:
                        dq_null *= 0.15 / n_norm
                    q_try = np.clip(q + dq_task + dq_null, self.lower, self.upper)
                    _, _, pe_t, re_t, cost_t = self._eval_pose_and_jac(
                        q_try, full_q, target_pos, target_rot, need_jac=False
                    )
                    if cost_t < cost:
                        q, p_err, r_err, cost = q_try, pe_t, re_t, cost_t
                        lam = max(1e-6, lam * 0.35)
                        accepted = True
                        break
                except np.linalg.LinAlgError:
                    pass

                q_try = np.clip(q + dq_task, self.lower, self.upper)
                if float(np.linalg.norm(q_try - q)) < 1e-12:
                    break
                _, _, pe_t, re_t, cost_t = self._eval_pose_and_jac(
                    q_try, full_q, target_pos, target_rot, need_jac=False
                )
                if cost_t < cost:
                    q, p_err, r_err, cost = q_try, pe_t, re_t, cost_t
                    lam = max(1e-6, lam * 0.35)
                    accepted = True
                    break
                lam *= 5.0

            if not accepted:
                break
            if p_err <= pos_tol and r_err <= ori_tol:
                break
            r_vec, jac, p_err, r_err, cost = self._eval_pose_and_jac(
                q, full_q, target_pos, target_rot, need_jac=True
            )

        # If converged near a joint limit (or inside torso zone when avoid_torso=True),
        # polish strictly inside the 1-DOF nullspace while keeping exact TCP pose.
        converged = (p_err <= pos_tol and r_err <= ori_tol)
        need_polish = self._limit_margin(q) < self.desired_margin or (
            avoid_torso and self._abduction_angle(q) < 0.65
        )
        if converged and need_polish:
            q, p_err, r_err = self._polish_limit_margin(
                q, anchor_q, full_q, target_pos, target_rot, pos_tol, ori_tol,
                avoid_torso=avoid_torso,
            )
            converged = (p_err <= pos_tol and r_err <= ori_tol)

        return q, converged, p_err, r_err, iters

    def _polish_limit_margin(self, q_start, anchor_q, full_q, target_pos, target_rot,
                             pos_tol, ori_tol, steps=10, avoid_torso=False):
        q = q_start.copy()
        eye7 = np.eye(7, dtype=float)
        _, _, best_p, best_r, _ = self._eval_pose_and_jac(
            q, full_q, target_pos, target_rot, need_jac=False
        )
        best_q = q.copy()
        best_margin = self._limit_margin(q)
        best_abd = self._abduction_angle(q)

        for _ in range(steps):
            if (not avoid_torso and best_margin >= self.desired_margin + 0.05) or (
                avoid_torso and best_margin >= self.desired_margin and best_abd >= 0.70
            ):
                break
            r_vec, jac, p_err, r_err, _ = self._eval_pose_and_jac(
                q, full_q, target_pos, target_rot, need_jac=True
            )
            jt_j = jac.T @ jac + 1e-5 * eye7
            try:
                dq_corr = np.linalg.solve(jt_j, jac.T @ r_vec)
                null_proj = eye7 - np.linalg.solve(jt_j, jac.T @ jac)
            except np.linalg.LinAlgError:
                break
            sec = self._limit_repulsion_gradient(
                q, anchor_q, prefer_margin=True, avoid_torso=avoid_torso
            )
            dq_null = null_proj @ sec
            n_norm = float(np.linalg.norm(dq_null))
            if n_norm < 1e-5:
                break
            if n_norm > 0.14:
                dq_null *= 0.14 / n_norm
            improved = False
            for alpha in (1.0, 0.5, 0.25):
                q_try = np.clip(q + dq_corr + alpha * dq_null, self.lower, self.upper)
                # One fast Newton correction step to snap back onto exact TCP pose.
                r_c, j_c, pe_c, re_c, _ = self._eval_pose_and_jac(
                    q_try, full_q, target_pos, target_rot, need_jac=True
                )
                try:
                    dq_snap = np.linalg.solve(j_c.T @ j_c + 1e-6 * eye7, j_c.T @ r_c)
                    q_try = np.clip(q_try + dq_snap, self.lower, self.upper)
                except np.linalg.LinAlgError:
                    pass
                _, _, pe_c, re_c, _ = self._eval_pose_and_jac(
                    q_try, full_q, target_pos, target_rot, need_jac=False
                )
                m_try = self._limit_margin(q_try)
                abd_try = self._abduction_angle(q_try)
                better = (
                    (avoid_torso and abd_try > best_abd + 0.01 and m_try >= min(best_margin, 0.05))
                    or (m_try > best_margin + 1e-4 and (not avoid_torso or abd_try >= best_abd - 0.02))
                )
                if pe_c <= pos_tol and re_c <= ori_tol and better:
                    q = q_try
                    best_q, best_p, best_r, best_margin, best_abd = (
                        q_try.copy(), pe_c, re_c, m_try, abd_try
                    )
                    improved = True
                    break
            if not improved:
                break
        return best_q, best_p, best_r

    def _sample_nullspace_branches(self, q_base, torso_values, target_pos, target_rot,
                                   pos_tol, ori_tol, step_rad=0.16, steps_per_dir=8):
        """Walk both directions along the exact 1-DOF SVD nullspace at constant TCP pose."""
        full_q = self.neutral.copy()
        full_q[self.torso_indices] = torso_values
        eye7 = np.eye(7, dtype=float)
        samples = []

        _, jac0, _, _, _ = self._eval_pose_and_jac(
            q_base, full_q, target_pos, target_rot, need_jac=True
        )
        try:
            _, _, vt0 = np.linalg.svd(jac0, full_matrices=True)
        except np.linalg.LinAlgError:
            return samples
        v0 = vt0[-1]
        # Orient v0 so +1 moves shoulder_roll outward away from waist_yaw_link.
        if self.abduct_sign * v0[1] < 0.0:
            v0 = -v0

        for direction in (1.0, -1.0):
            q_curr = q_base.copy()
            v_prev = direction * v0
            for _ in range(steps_per_dir):
                q_try = np.clip(q_curr + step_rad * v_prev, self.lower, self.upper)
                if float(np.linalg.norm(q_try - q_curr)) < 1e-4:
                    break
                # Snap back onto exact TCP pose (up to 3 damped Newton steps).
                snapped = False
                pe_c, re_c = 1e9, 1e9
                for _ in range(3):
                    r_c, j_c, pe_c, re_c, _ = self._eval_pose_and_jac(
                        q_try, full_q, target_pos, target_rot, need_jac=True
                    )
                    if pe_c <= pos_tol and re_c <= ori_tol:
                        snapped = True
                        break
                    try:
                        dq_snap = np.linalg.solve(j_c.T @ j_c + 1e-5 * eye7, j_c.T @ r_c)
                    except np.linalg.LinAlgError:
                        break
                    q_try = np.clip(q_try + dq_snap, self.lower, self.upper)
                if not snapped:
                    _, _, pe_c, re_c, _ = self._eval_pose_and_jac(
                        q_try, full_q, target_pos, target_rot, need_jac=False
                    )
                    snapped = (pe_c <= pos_tol and re_c <= ori_tol)
                if not snapped:
                    break
                if float(np.max(np.abs(q_try - q_curr))) < 0.02:
                    break
                q_curr = q_try
                samples.append((q_curr.copy(), pe_c, re_c, self._limit_margin(q_curr)))
                # Recompute continuous tangent for next step along the 1-DOF manifold.
                _, jac_n, _, _, _ = self._eval_pose_and_jac(
                    q_curr, full_q, target_pos, target_rot, need_jac=True
                )
                try:
                    _, _, vt_n = np.linalg.svd(jac_n, full_matrices=True)
                except np.linalg.LinAlgError:
                    break
                v_next = vt_n[-1]
                if float(np.dot(v_next, v_prev)) < 0.0:
                    v_next = -v_next
                v_prev = v_next
        return samples

    def _deduplicate_and_rank_candidates(self, raw_candidates, initial, avoid_torso=False,
                                         max_candidates=8):
        """Deduplicate converged solutions and order best collision-clearing branches first."""
        def rank_key(item):
            q, _p, _r, margin, delta = item
            abd = self._abduction_angle(q)
            if avoid_torso:
                if abd >= 0.40 and margin >= 0.05:
                    return (0, delta, -abd)
                if abd >= 0.28 and margin >= 0.02:
                    return (1, -abd, delta)
                return (2, -abd, -margin, delta)
            if margin >= self.desired_margin and abd >= 0.30:
                return (0, delta, -abd)
            if margin >= self.desired_margin:
                return (1, delta, -abd)
            if margin >= 0.05:
                return (2, -margin, delta)
            return (3, -margin, delta)

        ordered = sorted(raw_candidates, key=rank_key)
        unique = []
        for cand in ordered:
            q = cand[0]
            too_close = False
            for existing in unique:
                q_ex = existing[0]
                if (float(np.max(np.abs(q - q_ex))) < 0.12
                        and abs(float(q[1] - q_ex[1])) < 0.08):
                    too_close = True
                    break
            if not too_close:
                unique.append(cand)
            if len(unique) >= max_candidates * 2:
                break

        if not avoid_torso or len(unique) <= max_candidates:
            return unique[:max_candidates]

        selected = unique[: max(1, max_candidates // 2)]
        selected_ids = {id(item) for item in selected}
        by_abduction = sorted(
            [item for item in unique if id(item) not in selected_ids],
            key=lambda item: (-self._abduction_angle(item[0]), item[4]),
        )
        for item in by_abduction:
            if len(selected) >= max_candidates:
                break
            selected.append(item)
        return selected

    def solve(self, target_matrix, seed, torso, position_tolerance=0.001,
              orientation_tolerance=0.005, diversity=False, avoid_torso=False,
              max_candidates=8):
        position_tolerance = _tolerance(position_tolerance, MAX_POSITION_TOLERANCE,
                                        "position_tolerance")
        orientation_tolerance = _tolerance(orientation_tolerance, MAX_ORIENTATION_TOLERANCE,
                                           "orientation_tolerance")
        initial = _finite_vector(seed, 7, "seed")
        if (np.any(initial < self.lower - SEED_LIMIT_CLAMP_TOL)
                or np.any(initial > self.upper + SEED_LIMIT_CLAMP_TOL)):
            raise ValueError("arm seed outside URDF joint limits")
        initial = np.clip(initial, self.lower, self.upper)
        torso_values = self._torso_values(torso)
        torso_violations = self._torso_command_limit_violations(torso_values)

        target = _finite_vector(target_matrix, 16, "target_matrix").reshape(4, 4)
        if (not np.allclose(target[3], [0, 0, 0, 1], atol=1e-9)
                or not np.allclose(target[:3, :3].T @ target[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(target[:3, :3]), 1, atol=1e-6)):
            raise ValueError("target_matrix must be a rigid transform")
        target_pos = target[:3, 3].copy()
        target_rot = target[:3, :3].copy()

        start = time.perf_counter()
        result = {
            "success": False,
            "solver_version": VERSION,
            "model_sha256": self.model_sha256,
            "seed": initial.tolist(),
            "position_tolerance": position_tolerance,
            "orientation_tolerance": orientation_tolerance,
            "torso_is_optimized": False,
            "torso_feedback": dict(zip(TORSO_JOINTS, map(float, torso_values))),
            "torso_command_limit_violations": torso_violations,
            "reason": "not_converged",
        }

        current_fk = self._forward(initial, torso_values)
        current_xyz_error = current_fk[:3, 3] - target_pos
        current_position_error = float(np.linalg.norm(current_xyz_error))
        current_orientation_error = float(np.linalg.norm(
            pin.log3(current_fk[:3, :3] @ target_rot.T)))
        max_candidates = max(1, min(16, int(max_candidates)))
        diversity = bool(diversity)
        avoid_torso = bool(avoid_torso)
        if (not diversity
                and current_position_error <= position_tolerance
                and current_orientation_error <= orientation_tolerance):
            m_init = self._limit_margin(initial)
            result.update(
                success=True,
                reason="already_at_target",
                positions=initial.tolist(),
                candidates=[{
                    "positions": initial.tolist(),
                    "position_error": current_position_error,
                    "orientation_error": current_orientation_error,
                    "min_limit_margin": m_init,
                    "shoulder_roll": float(initial[1]),
                    "max_joint_delta": 0.0,
                }],
                position_error=current_position_error,
                position_error_xyz=current_xyz_error.tolist(),
                orientation_error=current_orientation_error,
                min_limit_margin=m_init,
                iterations=0,
                optimizer_status="not_needed",
                optimizer_success=True,
                max_joint_delta=0.0,
                solve_ms=(time.perf_counter() - start) * 1000.0,
            )
            return result

        # Attempt 0: start from caller seed for smooth continuous motion.
        solve_pos_tol = min(position_tolerance, 2e-4)
        solve_ori_tol = min(orientation_tolerance, 1e-3)
        q0, ok0, p0, r0, it0 = self._run_lm_seed(
            initial, initial, torso_values, target_pos, target_rot,
            solve_pos_tol, solve_ori_tol, prefer_margin=False, avoid_torso=avoid_torso,
        )
        ok0 = (p0 <= position_tolerance and r0 <= orientation_tolerance)
        m0 = self._limit_margin(q0)
        total_iters = it0

        converged_candidates = []
        best_failed = (p0 + r0, q0, p0, r0, m0)
        if ok0:
            converged_candidates.append((q0, p0, r0, m0, float(np.sum(np.abs(q0 - initial)))))

        # Fast exit if primary seed already converged cleanly (unless diversity mode requested).
        need_restarts = diversity or (not ok0) or (m0 < self.desired_margin) or (
            avoid_torso and self._abduction_angle(q0) < 0.40
        )
        if need_restarts:
            seed_pool = list(self._diversity_seeds) + list(self._extra_seeds) if diversity else list(self._extra_seeds)
            budget_s = 0.22 if diversity else 0.25
            for extra_seed in seed_pool:
                if time.perf_counter() - start >= budget_s:
                    break
                qc, okc, pc, rc, itc = self._run_lm_seed(
                    extra_seed, initial, torso_values, target_pos, target_rot,
                    solve_pos_tol, solve_ori_tol, prefer_margin=True, avoid_torso=avoid_torso,
                )
                okc = (pc <= position_tolerance and rc <= orientation_tolerance)
                total_iters += itc
                mc = self._limit_margin(qc)
                if okc:
                    converged_candidates.append((qc, pc, rc, mc, float(np.sum(np.abs(qc - initial)))))
                    if (not diversity) and mc >= self.desired_margin and len(converged_candidates) >= 2:
                        break
                elif (pc + rc) < best_failed[0]:
                    best_failed = (pc + rc, qc, pc, rc, mc)

        # In diversity mode, also walk the exact 1-DOF SVD nullspace from up to 2 distinct
        # converged solutions to smoothly sweep elbow swivel angles clear of waist_yaw_link.
        if diversity and converged_candidates and (time.perf_counter() - start < 0.25):
            sweep_bases = [converged_candidates[0][0]]
            for cand in converged_candidates[1:]:
                if float(np.max(np.abs(cand[0] - sweep_bases[0]))) >= 0.35:
                    sweep_bases.append(cand[0])
                    break
            for base_q in sweep_bases:
                for qs, ps, rs, ms in self._sample_nullspace_branches(
                    base_q, torso_values, target_pos, target_rot,
                    position_tolerance, orientation_tolerance,
                ):
                    converged_candidates.append(
                        (qs, ps, rs, ms, float(np.sum(np.abs(qs - initial))))
                    )

        if converged_candidates:
            ranked = self._deduplicate_and_rank_candidates(
                converged_candidates,
                initial,
                avoid_torso=avoid_torso,
                max_candidates=max_candidates if diversity else min(max_candidates, 4),
            )
            verified_candidates = []
            for cand_q, _p, _r, cand_m, _d in ranked:
                fk = self._forward(cand_q, torso_values)
                xyz_err = fk[:3, 3] - target_pos
                pos_err = float(np.linalg.norm(xyz_err))
                ori_err = float(np.linalg.norm(pin.log3(fk[:3, :3] @ target_rot.T)))
                within_limits = bool(
                    np.all(cand_q >= self.lower - 1e-6) and np.all(cand_q <= self.upper + 1e-6)
                )
                if within_limits and pos_err <= position_tolerance and ori_err <= orientation_tolerance:
                    verified_candidates.append({
                        "positions": cand_q.tolist(),
                        "position_error": pos_err,
                        "position_error_xyz": xyz_err.tolist(),
                        "orientation_error": ori_err,
                        "min_limit_margin": float(cand_m),
                        "shoulder_roll": float(cand_q[1]),
                        "max_joint_delta": float(np.max(np.abs(cand_q - initial))),
                    })
            if verified_candidates:
                primary = verified_candidates[0]
                result.update(
                    success=True,
                    reason="converged",
                    positions=primary["positions"],
                    candidates=verified_candidates,
                    position_error=primary["position_error"],
                    position_error_xyz=primary["position_error_xyz"],
                    orientation_error=primary["orientation_error"],
                    min_limit_margin=primary["min_limit_margin"],
                    iterations=total_iters,
                    optimizer_status="LM_Converged",
                    optimizer_success=True,
                    max_joint_delta=primary["max_joint_delta"],
                    solve_ms=(time.perf_counter() - start) * 1000.0,
                )
                return result

        _, fail_q, fail_p, fail_r, fail_m = best_failed
        fk = self._forward(fail_q, torso_values)
        xyz_error = fk[:3, 3] - target_pos
        result.update(
            success=False,
            reason="fk_residual",
            position_error=float(np.linalg.norm(xyz_error)),
            position_error_xyz=xyz_error.tolist(),
            orientation_error=float(np.linalg.norm(pin.log3(fk[:3, :3] @ target_rot.T))),
            min_limit_margin=fail_m,
            iterations=total_iters,
            optimizer_status="LM_Not_Converged",
            optimizer_success=False,
            max_joint_delta=float(np.max(np.abs(fail_q - initial))),
            solve_ms=(time.perf_counter() - start) * 1000.0,
        )
        return result
