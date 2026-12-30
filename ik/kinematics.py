"""URDF model loading, whitelist kinematic reduction, and thread-safe FK/Jacobian helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import logging
import math
import threading
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

from .config import EndEffectorConfig, RobotConfig
from .types import Pose


logger = logging.getLogger(__name__)


class RobotKinematics:
    """General-purpose Pinocchio kinematics engine driven by RobotConfig whitelists.

    Key properties:
    - Auto-discovers active joints along the kinematic chain from base_frame to each
      end-effector when not explicitly specified, locking all remaining joints
      (legs, head, dexterous hands, etc.).
    - Detects independent vs. coupled end-effector groups (e.g. decoupled fixed-base
      dual arms vs. waist-coupled dual arms).
    - Reuses thread-local pin.Data instances to avoid per-call allocations in hot loops.
    """

    def __init__(self, config: RobotConfig, *, strict_urdf_check: bool = False) -> None:
        self.config = config
        urdf_path = config.urdf_path
        if not urdf_path.is_file():
            raise FileNotFoundError(f"URDF file not found: {urdf_path}")

        urdf_bytes = urdf_path.read_bytes()
        self.urdf_sha256 = hashlib.sha256(urdf_bytes).hexdigest()

        root = ET.fromstring(urdf_bytes)
        xml_joints = root.findall("joint")
        if strict_urdf_check:
            if any(
                joint.get("type") not in {"fixed", "revolute", "prismatic"}
                or joint.find("mimic") is not None
                for joint in xml_joints
            ):
                raise ValueError("URDF must use a fixed base and bounded independent scalar joints")

        # Use scalar angles instead of Pinocchio's (cos, sin) coordinates, including
        # for joints that will be locked during reduction. Keep the source URDF intact.
        continuous_names: set[str] = set()
        for joint in xml_joints:
            if joint.get("type") != "continuous":
                continue
            continuous_names.add(joint.get("name", ""))
            joint.set("type", "revolute")
            limit = joint.find("limit")
            if limit is None:
                limit = ET.SubElement(joint, "limit")
            limit.attrib.update(lower="-1e12", upper="1e12")
            limit.attrib.setdefault("effort", "0")
            limit.attrib.setdefault("velocity", "0")

        if continuous_names:
            self.full_model = pin.buildModelFromXML(ET.tostring(root, encoding="unicode"))
        else:
            self.full_model = pin.buildModelFromUrdf(str(urdf_path))
        self._full_base_id = self._resolve_frame_id(self.full_model, config.base_frame)
        base_parent_joint = int(self.full_model.frames[self._full_base_id].parentJoint)

        # Resolve active joints per end-effector on the full model.
        ee_active_names: dict[str, tuple[str, ...]] = {}
        full_movable_names = {
            self.full_model.names[jid]: jid
            for jid in range(1, self.full_model.njoints)
            if self.full_model.joints[jid].nq > 0
        }

        for ee in config.end_effectors:
            parent_jid, _, _ = self._resolve_ee_on_full_model(ee)

            if ee.active_joints is not None:
                missing = [n for n in ee.active_joints if n not in full_movable_names]
                if missing:
                    raise ValueError(
                        f"End-effector '{ee.name}' references missing or non-movable joints: {missing}"
                    )
                ee_active_names[ee.name] = ee.active_joints
            else:
                discovered = self._discover_chain_joints(
                    self.full_model, parent_jid, stop_joint=base_parent_joint
                )
                if not discovered:
                    raise ValueError(
                        f"No movable joints found between base '{config.base_frame}' "
                        f"and end-effector '{ee.name}' ({ee.frame_name})"
                    )
                ee_active_names[ee.name] = discovered

        # Build lock configuration vector and lock every joint outside the active whitelist.
        active_union: set[str] = set()
        for names in ee_active_names.values():
            active_union.update(names)

        for field, values in (
            ("locked_joint_positions", config.locked_joint_positions),
            ("nominal_positions", config.nominal_positions),
        ):
            for name in values:
                if name not in full_movable_names:
                    raise ValueError(f"{field} references unknown or non-movable joint '{name}'")

        q_lock = pin.neutral(self.full_model)
        for jname, val in config.locked_joint_positions.items():
            if jname in active_union:
                logger.warning("Ignoring locked_joint_positions for active joint '%s'", jname)
                continue
            joint = self.full_model.joints[full_movable_names[jname]]
            if joint.nq == 1:
                q_lock[joint.idx_q] = float(val)

        lock_ids = [
            jid
            for jid in range(1, self.full_model.njoints)
            if self.full_model.joints[jid].nq > 0 and self.full_model.names[jid] not in active_union
        ]
        self._locked_joint_positions: dict[str, np.ndarray] = {}
        for jid in lock_ids:
            joint = self.full_model.joints[jid]
            self._locked_joint_positions[self.full_model.names[jid]] = q_lock[
                joint.idx_q : joint.idx_q + joint.nq
            ].copy()

        if lock_ids:
            self.model = pin.buildReducedModel(self.full_model, lock_ids, q_lock)
        else:
            self.model = self.full_model.copy()

        # Verify scalar 1-DOF joints in reduced model.
        reduced_names = tuple(self.model.names)[1:]
        if len(reduced_names) != self.model.nq or self.model.nq != self.model.nv:
            raise ValueError(
                "each active joint in the reduced model must have one position and one velocity coordinate"
            )

        self.joint_ids: dict[str, int] = {
            self.model.names[jid]: jid
            for jid in range(1, self.model.njoints)
            if self.model.joints[jid].nq > 0
        }
        self.joint_q_indices: dict[str, int] = {
            name: int(self.model.joints[jid].idx_q) for name, jid in self.joint_ids.items()
        }
        self.joint_v_indices: dict[str, int] = {
            name: int(self.model.joints[jid].idx_v) for name, jid in self.joint_ids.items()
        }
        self.active_joint_names: tuple[str, ...] = tuple(
            sorted(self.joint_ids.keys(), key=lambda n: self.joint_q_indices[n])
        )
        self.continuous_joint_names: tuple[str, ...] = tuple(
            name for name in self.active_joint_names if name in continuous_names
        )
        self.continuous_mask = np.zeros(self.nq, dtype=bool)
        self.revolute_mask = np.zeros(self.nq, dtype=bool)
        self.prismatic_mask = np.zeros(self.nq, dtype=bool)
        self.joint_types: dict[str, str] = {}
        for name, jid in self.joint_ids.items():
            joint = self.model.joints[jid]
            is_cont = name in continuous_names
            short = joint.shortname()
            is_rev = short.startswith("JointModelR")
            is_pris = short.startswith("JointModelP")
            self.continuous_mask[joint.idx_q] = is_cont
            self.revolute_mask[joint.idx_q] = is_rev
            self.prismatic_mask[joint.idx_q] = is_pris
            self.joint_types[name] = (
                "continuous"
                if is_cont
                else ("revolute" if is_rev else ("prismatic" if is_pris else short))
            )
        self.is_mixed_chain: bool = bool(
            np.any(self.prismatic_mask) and np.any(self.revolute_mask)
        )

        # Resolve base frame on reduced model.
        self.base_frame_id = self._resolve_frame_id(self.model, config.base_frame)
        self._base_is_moving = int(self.model.frames[self.base_frame_id].parentJoint) != 0
        if not self._base_is_moving:
            base_pl = self.model.frames[self.base_frame_id].placement
            self._base_is_identity_rot = bool(
                np.allclose(base_pl.rotation, np.eye(3), atol=1e-15)
            )
            self._base_is_identity_pose = bool(
                self._base_is_identity_rot
                and np.allclose(base_pl.translation, 0.0, atol=1e-15)
            )
            self._static_base_inv: pin.SE3 | None = (
                None if self._base_is_identity_pose else base_pl.inverse()
            )
        else:
            self._base_is_identity_rot = False
            self._base_is_identity_pose = False
            self._static_base_inv = None

        # Resolve or register end-effector frames on reduced model.
        self.ee_frame_ids: dict[str, int] = {}
        self.ee_joint_names: dict[str, tuple[str, ...]] = ee_active_names
        self.ee_q_indices: dict[str, np.ndarray] = {}
        self.ee_v_indices: dict[str, np.ndarray] = {}

        for ee in config.end_effectors:
            self.ee_frame_ids[ee.name] = self._attach_or_resolve_ee_on_reduced(ee)
            self.ee_q_indices[ee.name] = np.array(
                [self.joint_q_indices[n] for n in ee_active_names[ee.name]], dtype=int
            )
            self.ee_v_indices[ee.name] = np.array(
                [self.joint_v_indices[n] for n in ee_active_names[ee.name]], dtype=int
            )

        # Sanitize limits.
        self.lower_limits = np.asarray(self.model.lowerPositionLimit, dtype=float).copy()
        self.upper_limits = np.asarray(self.model.upperPositionLimit, dtype=float).copy()
        self.lower_limits[~np.isfinite(self.lower_limits) | (self.lower_limits < -1e10)] = -100.0
        self.upper_limits[~np.isfinite(self.upper_limits) | (self.upper_limits > 1e10)] = 100.0
        if np.any(self.lower_limits > self.upper_limits):
            raise ValueError("invalid joint position limits in URDF (lower > upper)")

        self.velocity_limits = np.asarray(self.model.velocityLimit, dtype=float).copy()

        # Comfortable nominal posture vector (clamped to limits).
        q_nom = np.clip(pin.neutral(self.model), self.lower_limits, self.upper_limits)
        for name, val in config.nominal_positions.items():
            if name in self.joint_q_indices:
                idx = self.joint_q_indices[name]
                q_nom[idx] = float(np.clip(float(val), self.lower_limits[idx], self.upper_limits[idx]))
        self.nominal_q = q_nom

        # Partition end-effectors into connected components based on shared active joints.
        self.ee_groups: tuple[tuple[str, ...], ...] = self._compute_ee_groups()
        self._thread_local = threading.local()

    @property
    def nq(self) -> int:
        return int(self.model.nq)

    @property
    def nv(self) -> int:
        return int(self.model.nv)

    def get_data(self) -> pin.Data:
        """Return a reusable thread-local pin.Data for the reduced model."""
        data = getattr(self._thread_local, "data", None)
        if data is None:
            data = self.model.createData()
            self._thread_local.data = data
        return data

    @staticmethod
    def _find_frame_id(model: pin.Model, frame_name: str) -> int:
        # A link and a joint can share a name, making an untyped lookup ambiguous.
        fid = model.getFrameId(frame_name, pin.FrameType.BODY)
        return int(fid if fid < model.nframes else model.getFrameId(frame_name))

    def _resolve_frame_id(self, model: pin.Model, frame_name: str) -> int:
        if not frame_name or frame_name == "universe":
            return 0
        fid = self._find_frame_id(model, frame_name)
        if fid < model.nframes:
            return fid
        raise ValueError(f"Frame '{frame_name}' not found in URDF model")

    def _resolve_ee_on_full_model(self, ee: EndEffectorConfig) -> tuple[int, pin.SE3, bool]:
        fid = self._find_frame_id(self.full_model, ee.frame_name)
        if fid < self.full_model.nframes:
            frame = self.full_model.frames[fid]
            return int(frame.parentJoint), frame.placement.copy(), ee.tool_offset is not None

        if ee.parent_joint is None:
            raise ValueError(
                f"End-effector frame '{ee.frame_name}' not found in URDF and no parent_joint was provided"
            )
        if not self.full_model.existJointName(ee.parent_joint):
            raise ValueError(
                f"End-effector parent_joint '{ee.parent_joint}' not found in URDF"
            )
        jid = int(self.full_model.getJointId(ee.parent_joint))
        return jid, pin.SE3.Identity(), True

    def _attach_or_resolve_ee_on_reduced(self, ee: EndEffectorConfig) -> int:
        return self._attach_or_resolve_ee(self.model, ee)

    def _attach_or_resolve_ee(self, model: pin.Model, ee: EndEffectorConfig) -> int:
        """Resolve the same TCP on either a reduced model or a full-model copy."""
        fid = self._find_frame_id(model, ee.frame_name)
        if fid < model.nframes:
            if ee.tool_offset is None:
                return fid
            custom_name = f"{ee.name}__tcp"
        else:
            assert ee.parent_joint is not None
            # buildReducedModel preserves a locked joint and its transform as a fixed frame.
            kind = (
                pin.FrameType.JOINT if model.existJointName(ee.parent_joint)
                else pin.FrameType.FIXED_JOINT
            )
            fid = model.getFrameId(ee.parent_joint, kind)
            if fid >= model.nframes:
                raise ValueError(f"parent_joint '{ee.parent_joint}' not found for EE '{ee.name}'")
            custom_name = ee.frame_name

        frame = model.frames[fid]
        placement = frame.placement
        if ee.tool_offset is not None:
            placement = placement * ee.tool_offset.to_se3()
        tcp = pin.Frame(custom_name, frame.parentJoint, fid, placement, pin.FrameType.OP_FRAME)
        return int(model.addFrame(tcp))

    @staticmethod
    def _discover_chain_joints(
        model: pin.Model,
        leaf_joint_id: int,
        *,
        stop_joint: int = 0,
    ) -> tuple[str, ...]:
        joints: list[str] = []
        jid = int(leaf_joint_id)
        while jid != 0 and jid != stop_joint:
            if model.joints[jid].nq > 0:
                joints.append(model.names[jid])
            jid = int(model.parents[jid])
        if jid != stop_joint:
            raise ValueError("End-effector is not a kinematic descendant of base_frame")
        joints.reverse()
        return tuple(joints)

    def _compute_ee_groups(self) -> tuple[tuple[str, ...], ...]:
        ee_names = [ee.name for ee in self.config.end_effectors]
        ee_sets = {name: set(self.ee_joint_names[name]) for name in ee_names}
        visited: set[str] = set()
        groups: list[tuple[str, ...]] = []
        for start in ee_names:
            if start in visited:
                continue
            comp: list[str] = []
            stack = [start]
            visited.add(start)
            while stack:
                curr = stack.pop()
                comp.append(curr)
                for other in ee_names:
                    if other not in visited and (ee_sets[curr] & ee_sets[other]):
                        visited.add(other)
                        stack.append(other)
            # Preserve config order inside each component.
            comp.sort(key=ee_names.index)
            groups.append(tuple(comp))
        return tuple(groups)

    def q_from_dict(
        self,
        positions: Mapping[str, float],
        *,
        default_q: np.ndarray | None = None,
        require_all: bool = True,
        limit_tolerance: float | None = None,
    ) -> np.ndarray:
        """Convert a joint-name -> angle mapping into the reduced model q vector."""
        if not isinstance(positions, Mapping):
            raise ValueError("positions must be a mapping from joint names to scalar angles")
        q = self.nominal_q.copy() if default_q is None else np.asarray(default_q, dtype=float).copy()
        for name in self.active_joint_names:
            if name not in positions:
                if require_all:
                    raise ValueError(f"missing joint position for '{name}'")
                continue
            val = float(positions[name])
            if not np.isfinite(val):
                raise ValueError(f"non-finite joint position for '{name}'")
            q[self.joint_q_indices[name]] = val

        if limit_tolerance is not None:
            if np.any(q < self.lower_limits - limit_tolerance) or np.any(
                q > self.upper_limits + limit_tolerance
            ):
                raise ValueError("joint position outside URDF limits beyond limit_tolerance")
            q = np.clip(q, self.lower_limits, self.upper_limits)
        return q

    def q_to_dict(
        self,
        q: Sequence[float] | np.ndarray,
        *,
        ee_name: str | None = None,
    ) -> dict[str, float]:
        """Convert a reduced q vector into a joint-name -> angle dictionary."""
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if q_arr.shape != (self.nq,):
            raise ValueError(f"expected q of length {self.nq}, got {q_arr.shape}")
        names = self.active_joint_names if ee_name is None else self.ee_joint_names[ee_name]
        return {name: float(q_arr[self.joint_q_indices[name]]) for name in names}

    def get_ee_q(self, q: Sequence[float] | np.ndarray, ee_name: str) -> np.ndarray:
        """Extract ordered joint angles for a specific end-effector chain."""
        if ee_name not in self.ee_q_indices:
            raise ValueError(f"unknown end-effector '{ee_name}'")
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if q_arr.shape != (self.nq,):
            raise ValueError(f"expected q of length {self.nq}, got {q_arr.shape}")
        return q_arr[self.ee_q_indices[ee_name]].copy()

    def forward_kinematics(
        self,
        q: Sequence[float] | np.ndarray,
        ee_names: Sequence[str] | None = None,
    ) -> dict[str, Pose]:
        """Compute end-effector poses expressed in base_frame."""
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if q_arr.shape != (self.nq,) or not np.isfinite(q_arr).all():
            raise ValueError(f"q must be a finite vector of length {self.nq}")
        data = self.get_data()
        pin.framesForwardKinematics(self.model, data, q_arr)
        base_inv = data.oMf[self.base_frame_id].inverse()
        selected = tuple(self.ee_frame_ids.keys()) if ee_names is None else ee_names
        poses: dict[str, Pose] = {}
        for name in selected:
            if name not in self.ee_frame_ids:
                raise ValueError(f"unknown end-effector '{name}'")
            rel = base_inv * data.oMf[self.ee_frame_ids[name]]
            poses[name] = Pose.from_se3(rel)
        return poses

    def pose_and_jacobian_in_base(
        self,
        q: np.ndarray,
        ee_name: str,
        *,
        precomputed_data: pin.Data | None = None,
        v_indices: Sequence[int] | np.ndarray | None = None,
    ) -> tuple[pin.SE3, np.ndarray]:
        """Return (T_base_ee, 6xN geometric Jacobian in base_frame) at q."""
        data = self.get_data() if precomputed_data is None else precomputed_data
        if precomputed_data is None:
            pin.computeJointJacobians(self.model, data, q)
            pin.updateFramePlacements(self.model, data)

        ee_id = self.ee_frame_ids[ee_name]
        base_pose = data.oMf[self.base_frame_id]
        rel_pose = base_pose.inverse() * data.oMf[ee_id]

        cols = self.ee_v_indices[ee_name] if v_indices is None else v_indices
        return rel_pose, self._relative_jacobian(
            self.model,
            data,
            self.base_frame_id,
            ee_id,
            cols,
            base_is_moving=self._base_is_moving,
            base_is_identity_rot=self._base_is_identity_rot,
        )

    @staticmethod
    def _relative_jacobian(
        model: pin.Model,
        data: pin.Data,
        base_id: int,
        ee_id: int,
        cols: Sequence[int] | np.ndarray,
        *,
        base_is_moving: bool,
        tool_axes: bool = False,
        base_is_identity_rot: bool = False,
        tool_mount: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Relative twist at the TCP origin, with joint Jacobians and frames up to date."""
        jac_ee = pin.getFrameJacobian(model, data, ee_id, pin.LOCAL_WORLD_ALIGNED).reshape(6, -1)
        if not base_is_moving and not tool_axes and base_is_identity_rot and tool_mount is None:
            return jac_ee[:, cols].copy()
        linear, angular = jac_ee[:3, cols], jac_ee[3:, cols]
        if base_is_moving:
            jac_base = pin.getFrameJacobian(
                model, data, base_id, pin.LOCAL_WORLD_ALIGNED
            ).reshape(6, -1)
            # Transfer the base twist to the TCP origin before subtracting it.
            r = data.oMf[ee_id].translation - data.oMf[base_id].translation
            omega = jac_base[3:, cols]
            linear = linear - jac_base[:3, cols] + pin.skew(r) @ omega
            angular = angular - omega
        if tool_mount is not None:
            t_mount, r_mount = tool_mount
            # Physical TCP = T_nom * T_mount => v_phys = v_nom - [R_world_nom @ t_mount]_x @ omega.
            if float(np.dot(t_mount, t_mount)) > 0.0:
                lever_world = data.oMf[ee_id].rotation @ t_mount
                linear = linear - pin.skew(lever_world) @ angular
            if tool_axes:
                rotation = (data.oMf[ee_id].rotation @ r_mount).T
            else:
                rotation = data.oMf[base_id].rotation.T
        else:
            rotation = data.oMf[ee_id if tool_axes else base_id].rotation.T
        result = np.empty((6, len(cols)), dtype=float)
        result[:3] = rotation @ linear
        result[3:] = rotation @ angular
        return result

    def config_fingerprint(self) -> str:
        """Stable cache key for the resolved model, TCPs, posture and position limits."""
        hasher = hashlib.sha256()
        hasher.update(self.urdf_sha256.encode("utf-8"))
        hasher.update(f"|base={self.config.base_frame}".encode("utf-8"))
        if self.continuous_joint_names:
            hasher.update(f"|continuous={self.continuous_joint_names}".encode("utf-8"))
        for ee in self.config.end_effectors:
            hasher.update(
                f"|ee={ee.name}:{ee.frame_name}:{ee.parent_joint}:{self.ee_joint_names[ee.name]}".encode("utf-8")
            )
            if ee.task_mode != "pose" or ee.task_weights is not None:
                hasher.update(f"|task={ee.task_mode}:{ee.task_weights}".encode("utf-8"))
            if ee.tool_offset is not None:
                hasher.update(ee.tool_offset.to_matrix().tobytes())
        for name, values in sorted(self._locked_joint_positions.items()):
            hasher.update(f"|locked={name}".encode("utf-8"))
            hasher.update(values.tobytes())
        hasher.update(self.nominal_q.tobytes())
        hasher.update(self.lower_limits.tobytes())
        hasher.update(self.upper_limits.tobytes())
        return hasher.hexdigest()[:16]


def base_yaw_residual_and_jac(
    cur_rot: np.ndarray,
    target_rot: np.ndarray,
    jac_ang_base: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None]:
    """Exact hemisphere-consistent base-Z yaw error and analytical Jacobian (-de/dq).

    Uses the twist-swing decomposition around base +Z on the hemisphere-aligned
    relative rotation ``R_rel = R_target' @ R_cur^T``:
    - Invariant to arbitrary pure roll/pitch swing ``exp([tx, ty, 0])``.
    - Properly aligns opposite-Z hemispheres (e.g. downward SCARA tool ``Rx(pi)``
      against an upright ``Pose.from_rpy(0, 0, yaw)`` target) by flipping the
      target about its local X-axis before taking the relative rotation, so tool-X
      heading stays exact and ``1 + R_rel[2, 2] >= 1.0`` (singularity-free).
    """
    r_rel = target_rot @ cur_rot.T
    if float(r_rel[2, 2]) < 0.0:
        # Opposite Z hemispheres (e.g. downward Rx(pi) tool vs upright target):
        # flip target about its local X-axis (diag(1, -1, -1)) so Z hemispheres match
        # while preserving horizontal tool-X heading.
        t_aligned = target_rot.copy()
        t_aligned[:, 1] = -t_aligned[:, 1]
        t_aligned[:, 2] = -t_aligned[:, 2]
        r_rel = t_aligned @ cur_rot.T

    a = float(r_rel[1, 0] - r_rel[0, 1])
    b = float(r_rel[0, 0] + r_rel[1, 1])
    rho2 = a * a + b * b
    if rho2 <= 1e-12:
        yaw_err = math.atan2(float(r_rel[1, 0]), float(r_rel[0, 0]))
        if jac_ang_base is None:
            return yaw_err, None
        return yaw_err, jac_ang_base[2:3].copy()

    yaw_err = math.atan2(a, b)
    if jac_ang_base is None:
        return yaw_err, None

    r02 = float(r_rel[0, 2])
    r12 = float(r_rel[1, 2])
    inv_rho2 = 1.0 / rho2
    # Exact analytical -d(yaw_err)/d(omega_base):
    # d(yaw_err)/d(omega_base) = [(b*r02 + a*r12)/rho2, (b*r12 - a*r02)/rho2, -1].
    w_row = np.array(
        [
            -(b * r02 + a * r12) * inv_rho2,
            (a * r02 - b * r12) * inv_rho2,
            1.0,
        ],
        dtype=float,
    )
    return yaw_err, (w_row @ jac_ang_base).reshape(1, -1)
