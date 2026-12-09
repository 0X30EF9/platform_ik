"""URDF model loading, whitelist kinematic reduction, and thread-safe FK/Jacobian helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
from pathlib import Path
import threading
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

from .config import EndEffectorConfig, RobotConfig
from .types import Pose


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

        xml_joints = ET.fromstring(urdf_bytes).findall("joint")
        if strict_urdf_check:
            if any(
                joint.get("type") not in {"fixed", "revolute", "prismatic"}
                or joint.find("mimic") is not None
                for joint in xml_joints
            ):
                raise ValueError("URDF must use a fixed base and bounded independent scalar joints")

        self.full_model = pin.buildModelFromUrdf(str(urdf_path))
        self._full_base_id = self._resolve_frame_id(self.full_model, config.base_frame)
        base_parent_joint = int(self.full_model.frames[self._full_base_id].parentJoint)

        # Resolve active joints per end-effector on the full model.
        ee_active_names: dict[str, tuple[str, ...]] = {}
        ee_source_info: dict[str, tuple[EndEffectorConfig, int, pin.SE3]] = {}
        full_movable_names = {
            self.full_model.names[jid]: jid
            for jid in range(1, self.full_model.njoints)
            if self.full_model.joints[jid].nq > 0
        }

        for ee in config.end_effectors:
            parent_jid, base_placement, needs_custom_frame = self._resolve_ee_on_full_model(ee)
            ee_source_info[ee.name] = (ee, parent_jid, base_placement)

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

        q_lock = pin.neutral(self.full_model)
        for jname, val in config.locked_joint_positions.items():
            if jname in full_movable_names:
                jid = full_movable_names[jname]
                if self.full_model.joints[jid].nq == 1:
                    q_lock[self.full_model.joints[jid].idx_q] = float(val)

        lock_ids = [
            jid
            for jid in range(1, self.full_model.njoints)
            if self.full_model.joints[jid].nq > 0 and self.full_model.names[jid] not in active_union
        ]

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

        # Resolve base frame on reduced model.
        self.base_frame_id = self._resolve_frame_id(self.model, config.base_frame)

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

    def _resolve_frame_id(self, model: pin.Model, frame_name: str) -> int:
        if not frame_name or frame_name == "universe":
            return 0
        # Prefer BODY frame when present, otherwise any frame type.
        body_id = model.getFrameId(frame_name, pin.FrameType.BODY)
        if body_id < model.nframes:
            return int(body_id)
        any_id = model.getFrameId(frame_name)
        if any_id < model.nframes:
            return int(any_id)
        raise ValueError(f"Frame '{frame_name}' not found in URDF model")

    def _resolve_ee_on_full_model(self, ee: EndEffectorConfig) -> tuple[int, pin.SE3, bool]:
        fid = self.full_model.getFrameId(ee.frame_name)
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
        fid = self.model.getFrameId(ee.frame_name)
        if fid < self.model.nframes:
            if ee.tool_offset is None:
                return int(fid)
            frame = self.model.frames[fid]
            custom_name = f"{ee.name}__tcp"
            placement = frame.placement * ee.tool_offset.to_se3()
            self.model.addFrame(
                pin.Frame(custom_name, frame.parentJoint, fid, placement, pin.FrameType.OP_FRAME)
            )
            return int(self.model.getFrameId(custom_name))

        assert ee.parent_joint is not None
        if not self.model.existJointName(ee.parent_joint):
            raise ValueError(
                f"parent_joint '{ee.parent_joint}' is not active in reduced model for EE '{ee.name}'"
            )
        jid = int(self.model.getJointId(ee.parent_joint))
        placement = pin.SE3.Identity() if ee.tool_offset is None else ee.tool_offset.to_se3()
        self.model.addFrame(pin.Frame(ee.frame_name, jid, placement, pin.FrameType.OP_FRAME))
        return int(self.model.getFrameId(ee.frame_name))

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

        jac_world = np.asarray(
            pin.getFrameJacobian(self.model, data, ee_id, pin.LOCAL_WORLD_ALIGNED),
            dtype=float,
        )
        cols = self.ee_v_indices[ee_name] if v_indices is None else v_indices
        r_base_from_world = base_pose.rotation.T
        jac_base = np.empty((6, len(cols)), dtype=float)
        jac_base[:3, :] = r_base_from_world @ jac_world[:3, cols]
        jac_base[3:, :] = r_base_from_world @ jac_world[3:, cols]
        return rel_pose, jac_base

    def config_fingerprint(self) -> str:
        """Stable SHA-256 hash of URDF + base frame + EE frames + active joints."""
        hasher = hashlib.sha256()
        hasher.update(self.urdf_sha256.encode("utf-8"))
        hasher.update(f"|base={self.config.base_frame}".encode("utf-8"))
        for ee in self.config.end_effectors:
            hasher.update(
                f"|ee={ee.name}:{ee.frame_name}:{self.ee_joint_names[ee.name]}".encode("utf-8")
            )
            if ee.tool_offset is not None:
                hasher.update(ee.tool_offset.to_matrix().tobytes())
        return hasher.hexdigest()[:16]
