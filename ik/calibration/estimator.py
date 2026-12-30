"""Robot-agnostic 6D kinematic self-calibration via Pinocchio + SciPy TRF.

Estimates per-arm joint zero-offsets (with collinear terminal joints gauge-fixed)
and 6D rigid tool mount offsets from monocular 2D marker corner observations
(e.g. OpenCV ArUco/AprilTag/ChArUco detections).

Includes:
- pre-optimization SVD identifiability & rank diagnostics;
- fixed workspace reference-marker camera-drift gate;
- holdout validation gate before approving a profile for freezing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares

from ..kinematics import RobotKinematics
from ..types import Pose
from .profile import ArmCalibration, CalibrationBounds, CalibrationProfile


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera with Brown-Conrady distortion and base-to-camera extrinsics."""

    K: np.ndarray
    T_cam_base: np.ndarray
    image_size: tuple[int, int]
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=float))

    def __post_init__(self) -> None:
        K = np.array(self.K, dtype=float, copy=True)
        T = np.array(self.T_cam_base, dtype=float, copy=True)
        dist = np.array(self.dist_coeffs, dtype=float, copy=True).ravel()
        if K.shape != (3, 3) or not np.all(np.isfinite(K)):
            raise ValueError("K must be a finite 3x3 matrix")
        if T.shape != (4, 4) or not np.all(np.isfinite(T)):
            raise ValueError("T_cam_base must be a finite 4x4 SE(3) matrix")
        if not np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-5) or np.linalg.det(T[:3, :3]) < 0.9:
            raise ValueError("T_cam_base upper-left 3x3 must be a proper rotation matrix")
        if dist.size < 5:
            dist = np.pad(dist, (0, 5 - dist.size))
        w, h = int(self.image_size[0]), int(self.image_size[1])
        if w <= 0 or h <= 0:
            raise ValueError("image_size must be positive (width, height)")
        K.setflags(write=False)
        T.setflags(write=False)
        dist.setflags(write=False)
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "T_cam_base", T)
        object.__setattr__(self, "dist_coeffs", dist)
        object.__setattr__(self, "image_size", (w, h))

    def project(self, points_base: np.ndarray) -> np.ndarray:
        """Project ``(N, 3)`` base-frame 3D points into ``(N, 2)`` image pixels."""
        pts = np.asarray(points_base, dtype=float)
        single = pts.ndim == 1
        if single:
            pts = pts[None, :]
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected (N, 3) points, got {pts.shape}")
        p_cam = pts @ self.T_cam_base[:3, :3].T + self.T_cam_base[:3, 3]
        z = p_cam[:, 2]
        if np.any(z <= 1e-6):
            raise ValueError("Points behind camera (z <= 0) cannot be projected")
        x = p_cam[:, 0] / z
        y = p_cam[:, 1] / z
        k1, k2, p1, p2, k3 = self.dist_coeffs[:5]
        if k1 != 0.0 or k2 != 0.0 or p1 != 0.0 or p2 != 0.0 or k3 != 0.0:
            r2 = x * x + y * y
            radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        else:
            xd, yd = x, y
        u = self.K[0, 0] * xd + self.K[0, 1] * yd + self.K[0, 2]
        v = self.K[1, 1] * yd + self.K[1, 2]
        uv = np.column_stack((u, v))
        return uv[0] if single else uv

    def to_dict(self) -> dict[str, Any]:
        return {
            "K": self.K.tolist(),
            "T_cam_base": self.T_cam_base.tolist(),
            "image_size": list(self.image_size),
            "dist_coeffs": self.dist_coeffs.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CameraModel:
        return cls(
            K=np.asarray(data["K"], dtype=float),
            T_cam_base=np.asarray(data["T_cam_base"], dtype=float),
            image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
            dist_coeffs=np.asarray(data.get("dist_coeffs", [0.0] * 5), dtype=float),
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> CameraModel:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class MarkerObservation:
    """One camera observation of rigidly mounted 3D points on an end-effector."""

    ee_name: str
    q_measured: np.ndarray
    local_points: np.ndarray
    observed_pixels: np.ndarray
    weight: float = 1.0
    timestamp: float | None = None

    def __post_init__(self) -> None:
        q = np.array(self.q_measured, dtype=float, copy=True).ravel()
        lp = np.array(self.local_points, dtype=float, copy=True)
        uv = np.array(self.observed_pixels, dtype=float, copy=True)
        if lp.ndim != 2 or lp.shape[1] != 3 or not np.all(np.isfinite(lp)):
            raise ValueError("local_points must be finite with shape (M, 3)")
        if uv.shape != (lp.shape[0], 2):
            raise ValueError(f"observed_pixels must have shape ({lp.shape[0]}, 2), got {uv.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError("q_measured must be finite")
        if not math.isfinite(self.weight) or self.weight <= 0.0:
            raise ValueError("weight must be positive and finite")
        q.setflags(write=False)
        lp.setflags(write=False)
        uv.setflags(write=False)
        object.__setattr__(self, "q_measured", q)
        object.__setattr__(self, "local_points", lp)
        object.__setattr__(self, "observed_pixels", uv)


@dataclass(frozen=True)
class ReferenceCheckResult:
    """Outcome of fixed workspace reference-marker drift verification."""

    ok: bool
    max_error_px: float
    rmse_px: float
    n_points: int
    reason: str = "ok"


def check_camera_reference_markers(
    camera: CameraModel,
    reference_points_base: np.ndarray,
    observed_pixels: np.ndarray,
    *,
    max_pixel_drift: float = 0.8,
) -> ReferenceCheckResult:
    """Reject bumped or drifted cameras using fixed multi-height reference markers."""
    pts = np.asarray(reference_points_base, dtype=float)
    obs = np.asarray(observed_pixels, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or obs.shape != (pts.shape[0], 2):
        raise ValueError("reference_points_base (N,3) and observed_pixels (N,2) must match")
    valid = np.all(np.isfinite(obs), axis=1)
    if int(np.sum(valid)) < 3:
        return ReferenceCheckResult(
            ok=False,
            max_error_px=math.inf,
            rmse_px=math.inf,
            n_points=int(np.sum(valid)),
            reason="insufficient_reference_points",
        )
    predicted = camera.project(pts[valid])
    err = np.linalg.norm(predicted - obs[valid], axis=1)
    max_err = float(np.max(err))
    rmse = float(np.sqrt(np.mean(err * err)))
    ok = max_err <= float(max_pixel_drift)
    return ReferenceCheckResult(
        ok=ok,
        max_error_px=max_err,
        rmse_px=rmse,
        n_points=int(np.sum(valid)),
        reason="ok" if ok else "camera_drift_detected",
    )


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Pre-regularization Jacobian SVD diagnostic for one end-effector chain."""

    ee_name: str
    param_names: tuple[str, ...]
    rank: int
    n_params: int
    singular_values: tuple[float, ...]
    condition_number: float | None

    @property
    def full_rank(self) -> bool:
        return self.rank == self.n_params


@dataclass(frozen=True)
class CalibrationResult:
    """Output of KinematicCalibrator.fit() including validation & acceptance gate."""

    profile: CalibrationProfile
    identifiability: dict[str, IdentifiabilityReport]
    train_pixel_rmse: dict[str, float]
    val_pixel_rmse: dict[str, float]
    accepted: bool
    rejection_reasons: tuple[str, ...]


class KinematicCalibrator:
    """Estimate gauge-fixed joint zero-offsets and 6D tool mount offsets per EE."""

    def __init__(
        self,
        kinematics: RobotKinematics,
        camera: CameraModel,
        *,
        fixed_joint_indices: Mapping[str, Sequence[int]] | None = None,
        bounds: CalibrationBounds | None = None,
    ) -> None:
        self.kinematics = kinematics
        self.camera = camera
        self.bounds = bounds or CalibrationBounds()
        self._fixed_override = {
            ee: tuple(sorted(set(int(i) for i in idxs)))
            for ee, idxs in (fixed_joint_indices or {}).items()
        }

    def _ee_chain_info(self, ee_name: str) -> tuple[np.ndarray, tuple[str, ...], tuple[int, ...], tuple[int, ...]]:
        if ee_name not in self.kinematics.ee_joint_names:
            raise ValueError(f"Unknown end-effector '{ee_name}'")
        index_by_name = {name: i for i, name in enumerate(self.kinematics.active_joint_names)}
        chain_names = tuple(self.kinematics.ee_joint_names[ee_name])
        chain_indices = np.asarray([index_by_name[name] for name in chain_names], dtype=int)
        if ee_name in self._fixed_override:
            fixed = self._fixed_override[ee_name]
        else:
            # Gauge-fix the terminal joint of the chain by default: rotating a
            # rigid wrist-mounted target about the final joint is collinear with
            # the 6D rigid tool transform and would otherwise drop rank by 1.
            fixed = (len(chain_indices) - 1,) if len(chain_indices) > 0 else ()
        free = tuple(i for i in range(len(chain_indices)) if i not in fixed)
        return chain_indices, chain_names, fixed, free

    def _param_layout(self, ee_name: str) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
        _, chain_names, _, free = self._ee_chain_info(ee_name)
        names = tuple(f"bias:{chain_names[i]}" for i in free) + (
            "tool_tx", "tool_ty", "tool_tz", "tool_rx", "tool_ry", "tool_rz",
        )
        scales = np.array([0.01] * len(free) + [0.005] * 3 + [0.01] * 3, dtype=float)
        # Keep box bounds slightly wider than radial release bounds so the
        # optimizer can converge cleanly before the final admissibility check.
        b_lim = self.bounds.max_joint_offset_rad * 1.5
        t_lim = self.bounds.max_tool_translation_m * 1.5
        w_lim = self.bounds.max_tool_rotation_rad * 1.5
        hi = np.array([b_lim] * len(free) + [t_lim] * 3 + [w_lim] * 3, dtype=float)
        return names, scales, -hi, hi

    def _unpack_arm(self, ee_name: str, x: np.ndarray) -> ArmCalibration:
        _, chain_names, fixed, free = self._ee_chain_info(ee_name)
        b = np.zeros(len(chain_names), dtype=float)
        n_free = len(free)
        for pos, idx in enumerate(free):
            b[idx] = float(x[pos])
        t = np.asarray(x[n_free : n_free + 3], dtype=float)
        w = np.asarray(x[n_free + 3 : n_free + 6], dtype=float)
        return ArmCalibration(
            ee_name=ee_name,
            joint_names=chain_names,
            joint_offsets=b,
            tool_translation=t,
            tool_rotvec=w,
            fixed_joint_indices=fixed,
        )

    def _predict_pixels(
        self,
        ee_name: str,
        x: np.ndarray,
        observations: Sequence[MarkerObservation],
    ) -> np.ndarray:
        arm = self._unpack_arm(ee_name, x)
        chain_indices, _, _, _ = self._ee_chain_info(ee_name)
        r_mount = arm.mount_rotation()
        t_mount = arm.tool_translation
        residuals: list[np.ndarray] = []
        for obs in observations:
            q_act = obs.q_measured.copy()
            q_act[chain_indices] += arm.joint_offsets
            nom_pose = self.kinematics.forward_kinematics(q_act, ee_names=(ee_name,))[ee_name]
            # Marker points mounted on the tilted/shifted physical tool body:
            # p_local_phys = t_mount + R_mount @ p_local_nom
            p_local_phys = obs.local_points @ r_mount.T + t_mount
            p_base = p_local_phys @ nom_pose.rotation.T + nom_pose.position
            valid = np.all(np.isfinite(obs.observed_pixels), axis=1)
            if not np.any(valid):
                continue
            pred_uv = self.camera.project(p_base[valid])
            diff = (pred_uv - obs.observed_pixels[valid]) * math.sqrt(obs.weight)
            residuals.append(diff.ravel())
        if not residuals:
            raise ValueError(f"No valid pixel observations for end-effector '{ee_name}'")
        return np.concatenate(residuals)

    def _pixel_rmse(self, ee_name: str, x: np.ndarray, observations: Sequence[MarkerObservation]) -> float:
        arm = self._unpack_arm(ee_name, x)
        chain_indices, _, _, _ = self._ee_chain_info(ee_name)
        r_mount = arm.mount_rotation()
        t_mount = arm.tool_translation
        sq_errs: list[np.ndarray] = []
        for obs in observations:
            q_act = obs.q_measured.copy()
            q_act[chain_indices] += arm.joint_offsets
            nom_pose = self.kinematics.forward_kinematics(q_act, ee_names=(ee_name,))[ee_name]
            p_local_phys = obs.local_points @ r_mount.T + t_mount
            p_base = p_local_phys @ nom_pose.rotation.T + nom_pose.position
            valid = np.all(np.isfinite(obs.observed_pixels), axis=1)
            if not np.any(valid):
                continue
            pred_uv = self.camera.project(p_base[valid])
            diff = pred_uv - obs.observed_pixels[valid]
            sq_errs.append(np.sum(diff * diff, axis=1))
        if not sq_errs:
            return math.inf
        all_sq = np.concatenate(sq_errs)
        return float(np.sqrt(np.mean(all_sq)))

    def check_identifiability(
        self,
        ee_name: str,
        observations: Sequence[MarkerObservation],
        *,
        rank_tol: float = 1e-4,
    ) -> IdentifiabilityReport:
        """Compute unregularized scaled Jacobian SVD at zero offsets."""
        names, scales, _, _ = self._param_layout(ee_name)
        n = len(names)
        x0 = np.zeros(n, dtype=float)
        r0 = self._predict_pixels(ee_name, x0, observations)
        jac = np.empty((r0.size, n), dtype=float)
        eps = 1e-6
        for j in range(n):
            dx = np.zeros(n, dtype=float)
            dx[j] = eps
            r_plus = self._predict_pixels(ee_name, x0 + dx, observations)
            r_minus = self._predict_pixels(ee_name, x0 - dx, observations)
            jac[:, j] = ((r_plus - r_minus) / (2.0 * eps)) * scales[j]
        s = np.linalg.svd(jac, compute_uv=False)
        threshold = max(rank_tol, 1e-6 * float(s[0])) if s.size else rank_tol
        rank = int(np.sum(s > threshold))
        cond = float(s[0] / s[-1]) if (rank == n and s[-1] > 0.0) else None
        return IdentifiabilityReport(
            ee_name=ee_name,
            param_names=names,
            rank=rank,
            n_params=n,
            singular_values=tuple(float(v) for v in s),
            condition_number=cond,
        )

    def _group_param_layout(
        self,
        group_ees: Sequence[str],
    ) -> tuple[
        tuple[str, ...],
        tuple[int, ...],
        dict[str, tuple[int, ...]],
        tuple[str, ...],
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Build a shared-joint parameter layout for a coupled EE group."""
        index_by_name = {name: i for i, name in enumerate(self.kinematics.active_joint_names)}
        # Count how many EEs in this group share each joint so shared torso/waist joints
        # receive a single joint-offset variable and are never gauge-fixed by default.
        joint_ee_counts: dict[str, int] = {}
        for ee in group_ees:
            for jn in self.kinematics.ee_joint_names[ee]:
                joint_ee_counts[jn] = joint_ee_counts.get(jn, 0) + 1

        fixed_by_ee: dict[str, tuple[int, ...]] = {}
        fixed_joint_names: set[str] = set()
        for ee in group_ees:
            chain_names = tuple(self.kinematics.ee_joint_names[ee])
            if ee in self._fixed_override:
                fixed = self._fixed_override[ee]
            else:
                # Prefer gauge-fixing the terminal private (non-shared) wrist joint.
                priv = [i for i, jn in enumerate(chain_names) if joint_ee_counts[jn] == 1]
                fixed = (priv[-1],) if priv else ((len(chain_names) - 1,) if chain_names else ())
            fixed_by_ee[ee] = fixed
            for idx in fixed:
                if 0 <= idx < len(chain_names):
                    fixed_joint_names.add(chain_names[idx])

        ordered_free_joints: list[str] = []
        seen: set[str] = set()
        for ee in group_ees:
            for jn in self.kinematics.ee_joint_names[ee]:
                if jn not in seen and jn not in fixed_joint_names:
                    seen.add(jn)
                    ordered_free_joints.append(jn)
        free_joint_names = tuple(ordered_free_joints)
        free_q_indices = tuple(index_by_name[jn] for jn in free_joint_names)

        param_names: list[str] = [f"bias:{jn}" for jn in free_joint_names]
        scales_list: list[float] = [0.01] * len(free_joint_names)
        b_lim = self.bounds.max_joint_offset_rad * 1.5
        t_lim = self.bounds.max_tool_translation_m * 1.5
        w_lim = self.bounds.max_tool_rotation_rad * 1.5
        hi_list: list[float] = [b_lim] * len(free_joint_names)
        for ee in group_ees:
            param_names.extend(
                [
                    f"{ee}:tool_tx", f"{ee}:tool_ty", f"{ee}:tool_tz",
                    f"{ee}:tool_rx", f"{ee}:tool_ry", f"{ee}:tool_rz",
                ]
            )
            scales_list.extend([0.005] * 3 + [0.01] * 3)
            hi_list.extend([t_lim] * 3 + [w_lim] * 3)
        scales = np.asarray(scales_list, dtype=float)
        hi = np.asarray(hi_list, dtype=float)
        return free_joint_names, free_q_indices, fixed_by_ee, tuple(param_names), scales, -hi, hi

    def _unpack_group(
        self,
        group_ees: Sequence[str],
        x: np.ndarray,
        free_joint_names: Sequence[str],
        fixed_by_ee: Mapping[str, tuple[int, ...]],
    ) -> dict[str, ArmCalibration]:
        n_free = len(free_joint_names)
        bias_by_name = {jn: float(x[i]) for i, jn in enumerate(free_joint_names)}
        arms: dict[str, ArmCalibration] = {}
        for k, ee in enumerate(group_ees):
            chain_names = tuple(self.kinematics.ee_joint_names[ee])
            b = np.array([bias_by_name.get(jn, 0.0) for jn in chain_names], dtype=float)
            base = n_free + 6 * k
            t = np.asarray(x[base : base + 3], dtype=float)
            w = np.asarray(x[base + 3 : base + 6], dtype=float)
            arms[ee] = ArmCalibration(
                ee_name=ee,
                joint_names=chain_names,
                joint_offsets=b,
                tool_translation=t,
                tool_rotvec=w,
                fixed_joint_indices=fixed_by_ee[ee],
            )
        return arms

    def _predict_group_pixels(
        self,
        group_ees: Sequence[str],
        x: np.ndarray,
        free_joint_names: Sequence[str],
        fixed_by_ee: Mapping[str, tuple[int, ...]],
        obs_by_ee: Mapping[str, Sequence[MarkerObservation]],
    ) -> np.ndarray:
        arms = self._unpack_group(group_ees, x, free_joint_names, fixed_by_ee)
        index_by_name = {name: i for i, name in enumerate(self.kinematics.active_joint_names)}
        residuals: list[np.ndarray] = []
        for ee in group_ees:
            arm = arms[ee]
            chain_indices = np.asarray([index_by_name[jn] for jn in arm.joint_names], dtype=int)
            r_mount = arm.mount_rotation()
            t_mount = arm.tool_translation
            for obs in obs_by_ee[ee]:
                q_act = obs.q_measured.copy()
                q_act[chain_indices] += arm.joint_offsets
                nom_pose = self.kinematics.forward_kinematics(q_act, ee_names=(ee,))[ee]
                p_local_phys = obs.local_points @ r_mount.T + t_mount
                p_base = p_local_phys @ nom_pose.rotation.T + nom_pose.position
                valid = np.all(np.isfinite(obs.observed_pixels), axis=1)
                if not np.any(valid):
                    continue
                pred_uv = self.camera.project(p_base[valid])
                diff = (pred_uv - obs.observed_pixels[valid]) * math.sqrt(obs.weight)
                residuals.append(diff.ravel())
        if not residuals:
            raise ValueError(f"No valid pixel observations for coupled group {tuple(group_ees)}")
        return np.concatenate(residuals)

    def _pixel_rmse_arm(
        self,
        arm: ArmCalibration,
        observations: Sequence[MarkerObservation],
    ) -> float:
        index_by_name = {name: i for i, name in enumerate(self.kinematics.active_joint_names)}
        chain_indices = np.asarray([index_by_name[jn] for jn in arm.joint_names], dtype=int)
        r_mount = arm.mount_rotation()
        t_mount = arm.tool_translation
        sq_errs: list[np.ndarray] = []
        for obs in observations:
            q_act = obs.q_measured.copy()
            q_act[chain_indices] += arm.joint_offsets
            nom_pose = self.kinematics.forward_kinematics(q_act, ee_names=(arm.ee_name,))[arm.ee_name]
            p_local_phys = obs.local_points @ r_mount.T + t_mount
            p_base = p_local_phys @ nom_pose.rotation.T + nom_pose.position
            valid = np.all(np.isfinite(obs.observed_pixels), axis=1)
            if not np.any(valid):
                continue
            pred_uv = self.camera.project(p_base[valid])
            diff = pred_uv - obs.observed_pixels[valid]
            sq_errs.append(np.sum(diff * diff, axis=1))
        if not sq_errs:
            return math.inf
        all_sq = np.concatenate(sq_errs)
        return float(np.sqrt(np.mean(all_sq)))

    def fit(
        self,
        train_observations: Sequence[MarkerObservation],
        val_observations: Sequence[MarkerObservation] | None = None,
        *,
        robot_name: str,
        max_val_pixel_rmse: float = 1.5,
        loss: str = "soft_l1",
        f_scale: float = 1.0,
        max_nfev: int = 200,
    ) -> CalibrationResult:
        """Fit gauge-fixed 6D calibration (jointly across shared-joint EE groups) and run checks."""
        train_by_ee: dict[str, list[MarkerObservation]] = {}
        for obs in train_observations:
            train_by_ee.setdefault(obs.ee_name, []).append(obs)
        if not train_by_ee:
            raise ValueError("train_observations must not be empty")

        val_by_ee: dict[str, list[MarkerObservation]] = {}
        for obs in (val_observations or ()):
            val_by_ee.setdefault(obs.ee_name, []).append(obs)

        arms: dict[str, ArmCalibration] = {}
        identifiability: dict[str, IdentifiabilityReport] = {}
        train_rmse: dict[str, float] = {}
        val_rmse: dict[str, float] = {}
        reasons: list[str] = []

        # Partition observed end-effectors by kinematic connectivity groups so arms
        # sharing torso/waist joints share a single joint-offset parameter.
        ordered_groups: list[tuple[str, ...]] = []
        grouped_ees: set[str] = set()
        for group in self.kinematics.ee_groups:
            present = tuple(ee for ee in group if ee in train_by_ee)
            if present:
                ordered_groups.append(present)
                grouped_ees.update(present)
        for ee_name in sorted(train_by_ee):
            if ee_name not in grouped_ees:
                ordered_groups.append((ee_name,))

        for group_ees in ordered_groups:
            if len(group_ees) == 1:
                ee_name = group_ees[0]
                ee_obs = train_by_ee[ee_name]
                ident = self.check_identifiability(ee_name, ee_obs)
                identifiability[ee_name] = ident
                if not ident.full_rank:
                    reasons.append(
                        f"{ee_name}: rank-deficient Jacobian ({ident.rank}/{ident.n_params}); add diverse wrist poses"
                    )
                _, scales, lo, hi = self._param_layout(ee_name)
                x0 = np.zeros(len(scales), dtype=float)
                opt = least_squares(
                    lambda x, name=ee_name, obs=ee_obs: self._predict_pixels(name, x, obs),
                    x0=x0,
                    bounds=(lo, hi),
                    method="trf",
                    loss=loss,
                    f_scale=f_scale,
                    x_scale=scales,
                    max_nfev=max_nfev,
                )
                arm = self._unpack_arm(ee_name, opt.x)
                arms[ee_name] = arm
                tr = self._pixel_rmse(ee_name, opt.x, ee_obs)
                train_rmse[ee_name] = tr
                if not arm.admissible(self.bounds):
                    reasons.append(f"{ee_name}: fitted parameters exceed physical admissibility bounds")
                if ee_name in val_by_ee:
                    vr = self._pixel_rmse(ee_name, opt.x, val_by_ee[ee_name])
                    val_rmse[ee_name] = vr
                    if vr > max_val_pixel_rmse:
                        reasons.append(f"{ee_name}: validation RMSE {vr:.3f} px > {max_val_pixel_rmse:.3f} px")
                elif tr > max_val_pixel_rmse:
                    reasons.append(f"{ee_name}: train RMSE {tr:.3f} px > {max_val_pixel_rmse:.3f} px")
            else:
                # Jointly calibrate all EEs in the coupled group with shared joint offsets.
                free_jns, _, fixed_by_ee, p_names, scales, lo, hi = self._group_param_layout(group_ees)
                n_p = len(p_names)
                x0 = np.zeros(n_p, dtype=float)
                r0 = self._predict_group_pixels(group_ees, x0, free_jns, fixed_by_ee, train_by_ee)
                jac = np.empty((r0.size, n_p), dtype=float)
                eps = 1e-6
                for j in range(n_p):
                    dx = np.zeros(n_p, dtype=float)
                    dx[j] = eps
                    r_p = self._predict_group_pixels(group_ees, x0 + dx, free_jns, fixed_by_ee, train_by_ee)
                    r_m = self._predict_group_pixels(group_ees, x0 - dx, free_jns, fixed_by_ee, train_by_ee)
                    jac[:, j] = ((r_p - r_m) / (2.0 * eps)) * scales[j]
                s_vals = np.linalg.svd(jac, compute_uv=False)
                thresh = max(1e-4, 1e-6 * float(s_vals[0])) if s_vals.size else 1e-4
                rank = int(np.sum(s_vals > thresh))
                cond = float(s_vals[0] / s_vals[-1]) if (rank == n_p and s_vals[-1] > 0.0) else None
                group_label = "+".join(group_ees)
                group_ident = IdentifiabilityReport(
                    ee_name=group_label,
                    param_names=p_names,
                    rank=rank,
                    n_params=n_p,
                    singular_values=tuple(float(v) for v in s_vals),
                    condition_number=cond,
                )
                for ee_name in group_ees:
                    identifiability[ee_name] = group_ident
                if not group_ident.full_rank:
                    reasons.append(
                        f"{group_label}: rank-deficient Jacobian ({rank}/{n_p}); add diverse wrist poses"
                    )
                opt = least_squares(
                    lambda x, g=group_ees, fj=free_jns, fb=fixed_by_ee: self._predict_group_pixels(
                        g, x, fj, fb, train_by_ee
                    ),
                    x0=x0,
                    bounds=(lo, hi),
                    method="trf",
                    loss=loss,
                    f_scale=f_scale,
                    x_scale=scales,
                    max_nfev=max_nfev,
                )
                fitted_arms = self._unpack_group(group_ees, opt.x, free_jns, fixed_by_ee)
                for ee_name, arm in fitted_arms.items():
                    arms[ee_name] = arm
                    tr = self._pixel_rmse_arm(arm, train_by_ee[ee_name])
                    train_rmse[ee_name] = tr
                    if not arm.admissible(self.bounds):
                        reasons.append(f"{ee_name}: fitted parameters exceed physical admissibility bounds")
                    if ee_name in val_by_ee:
                        vr = self._pixel_rmse_arm(arm, val_by_ee[ee_name])
                        val_rmse[ee_name] = vr
                        if vr > max_val_pixel_rmse:
                            reasons.append(
                                f"{ee_name}: validation RMSE {vr:.3f} px > {max_val_pixel_rmse:.3f} px"
                            )
                    elif tr > max_val_pixel_rmse:
                        reasons.append(
                            f"{ee_name}: train RMSE {tr:.3f} px > {max_val_pixel_rmse:.3f} px"
                        )

        profile = CalibrationProfile(
            robot_name=robot_name,
            config_fingerprint=self.kinematics.config_fingerprint(),
            arms=arms,
            metadata={
                "train_pixel_rmse": train_rmse,
                "val_pixel_rmse": val_rmse,
                "identifiability_rank": {k: [v.rank, v.n_params] for k, v in identifiability.items()},
                "condition_number": {k: v.condition_number for k, v in identifiability.items()},
                "loss": loss,
            },
        )
        return CalibrationResult(
            profile=profile,
            identifiability=identifiability,
            train_pixel_rmse=train_rmse,
            val_pixel_rmse=val_rmse,
            accepted=len(reasons) == 0,
            rejection_reasons=tuple(reasons),
        )
