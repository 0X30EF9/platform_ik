"""Pure-stdlib HTTP server and REST API for the Platform IK engineering WebUI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import threading
import time
from types import ModuleType
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pinocchio as pin

from ..collision import Box, CollisionBody, CollisionModel
from ..config import PositionIKConfig, RobotConfig, TASK_MODES, VelocityIKConfig, validate_task_mode
from ..control import ControlMode, RobotControlSpec, UniversalIKController
from ..kinematics import RobotKinematics, base_yaw_residual_and_jac
from ..motion import NaturalMotionConfig, NaturalMotionPlanner
from ..profiles import RobotProfile, infer_profile_from_urdf
from ..types import Pose, Twist


STATIC_DIR = Path(__file__).resolve().parent / "static"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_BENCH_PATH = _REPO_ROOT / "benchmarks" / "multi_robot_bench.py"
_OBSTACLE_PRESETS: tuple[str, ...] = ("none", "front_box", "table")

_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}

_BENCH_MOD: ModuleType | None = None
_BENCH_LOCK = threading.Lock()


def _load_bench_module() -> ModuleType:
    """Import benchmarks/multi_robot_bench.py once without duplicating URDF XML."""
    global _BENCH_MOD
    with _BENCH_LOCK:
        if _BENCH_MOD is not None:
            return _BENCH_MOD
        if not _BENCH_PATH.is_file():
            raise FileNotFoundError(f"Benchmark module not found: {_BENCH_PATH}")
        spec = importlib.util.spec_from_file_location("platform_ik_multi_robot_bench", _BENCH_PATH)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load benchmark module from {_BENCH_PATH}")
        mod = importlib.util.module_from_spec(spec)
        import sys

        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _BENCH_MOD = mod
        return mod


def rot_matrix_to_rpy_deg(rot: np.ndarray) -> tuple[float, float, float]:
    """Inverse of ROS extrinsic XYZ RPY (R = Rz(yaw) @ Ry(pitch) @ Rx(roll)) in degrees."""
    r = np.asarray(rot, dtype=float)
    sp = float(np.clip(-r[2, 0], -1.0, 1.0))
    pitch = math.asin(sp)
    cp = math.cos(pitch)
    if abs(cp) > 1e-6:
        roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        roll = 0.0
        yaw = math.atan2(float(-r[0, 1]), float(r[1, 1]))
    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def _serialize_pose(pose: Pose) -> dict[str, Any]:
    pos = pose.position
    rpy = rot_matrix_to_rpy_deg(pose.rotation)
    quat = pose.to_quat()
    return {
        "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
        "pos_mm": [float(pos[0] * 1000.0), float(pos[1] * 1000.0), float(pos[2] * 1000.0)],
        "rpy_deg": [float(rpy[0]), float(rpy[1]), float(rpy[2])],
        "quat": [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])],
        "rot": [[float(c) for c in row] for row in pose.rotation],
    }


def _parse_single_pose(raw: Any, *, name: str = "target") -> Pose:
    if isinstance(raw, Pose):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be an object")

    if "pos_mm" in raw:
        pos_mm = np.asarray(raw["pos_mm"], dtype=float).reshape(-1)
        if pos_mm.shape != (3,) or not np.isfinite(pos_mm).all():
            raise ValueError(f"{name}.pos_mm must contain 3 finite numbers")
        pos_m = pos_mm / 1000.0
    elif "pos" in raw:
        pos_m = np.asarray(raw["pos"], dtype=float).reshape(-1)
        if pos_m.shape != (3,) or not np.isfinite(pos_m).all():
            raise ValueError(f"{name}.pos must contain 3 finite numbers")
    elif all(k in raw for k in ("x_mm", "y_mm", "z_mm")):
        pos_m = np.array(
            [float(raw["x_mm"]) / 1000.0, float(raw["y_mm"]) / 1000.0, float(raw["z_mm"]) / 1000.0],
            dtype=float,
        )
    else:
        raise ValueError(f"{name} requires 'pos_mm', 'pos', or ('x_mm', 'y_mm', 'z_mm')")

    if "rpy_deg" in raw:
        rpy = np.asarray(raw["rpy_deg"], dtype=float).reshape(-1)
        if rpy.shape != (3,) or not np.isfinite(rpy).all():
            raise ValueError(f"{name}.rpy_deg must contain 3 finite numbers")
        return Pose.from_rpy(
            float(rpy[0]),
            float(rpy[1]),
            float(rpy[2]),
            x=float(pos_m[0]),
            y=float(pos_m[1]),
            z=float(pos_m[2]),
            degrees=True,
        )
    if all(k in raw for k in ("rx_deg", "ry_deg", "rz_deg")):
        return Pose.from_rpy(
            float(raw["rx_deg"]),
            float(raw["ry_deg"]),
            float(raw["rz_deg"]),
            x=float(pos_m[0]),
            y=float(pos_m[1]),
            z=float(pos_m[2]),
            degrees=True,
        )
    if "quat" in raw:
        return Pose.from_pos_quat(pos_m, raw["quat"])
    if "rot" in raw:
        return Pose(pos_m, np.asarray(raw["rot"], dtype=float))
    return Pose(pos_m, np.eye(3, dtype=float))


def _parse_single_twist(raw: Any, *, name: str = "twist") -> Twist:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be an object")
    if "linear_mm_s" in raw:
        lin = np.asarray(raw["linear_mm_s"], dtype=float).reshape(-1) / 1000.0
    elif "linear_m_s" in raw:
        lin = np.asarray(raw["linear_m_s"], dtype=float).reshape(-1)
    else:
        lin = np.zeros(3, dtype=float)
    if lin.shape != (3,) or not np.isfinite(lin).all():
        raise ValueError(f"{name} linear velocity must contain 3 finite numbers")

    if "angular_deg_s" in raw:
        ang = np.radians(np.asarray(raw["angular_deg_s"], dtype=float).reshape(-1))
    elif "angular_rad_s" in raw:
        ang = np.asarray(raw["angular_rad_s"], dtype=float).reshape(-1)
    else:
        ang = np.zeros(3, dtype=float)
    if ang.shape != (3,) or not np.isfinite(ang).all():
        raise ValueError(f"{name} angular velocity must contain 3 finite numbers")

    frame = str(raw.get("frame", "base")).strip().lower()
    if frame not in ("base", "tool"):
        raise ValueError(f"{name}.frame must be 'base' or 'tool', got {frame!r}")
    return Twist(
        linear_m_s=(float(lin[0]), float(lin[1]), float(lin[2])),
        angular_rad_s=(float(ang[0]), float(ang[1]), float(ang[2])),
        frame=frame,
    )


def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _normalize_obstacle_preset(raw: Any) -> str:
    if raw is None:
        return "none"
    val = str(raw).strip().lower()
    if val in ("", "none", "off"):
        return "none"
    if val in ("front_box", "box"):
        return "front_box"
    if val == "table":
        return "table"
    raise ValueError(f"Unsupported obstacle preset {raw!r}. Expected one of: {list(_OBSTACLE_PRESETS)}")


def _parse_bool_flag(raw: Any, *, name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "on", "yes"):
            return True
        if low in ("false", "0", "off", "no"):
            return False
    raise ValueError(f"{name} must be a boolean")


def _sanitize_wireframe_geometry(raw: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    out["min_clearance_m"] = _finite_or_none(out.get("min_clearance_m"))
    out["min_clearance_mm"] = _finite_or_none(out.get("min_clearance_mm"))
    out["margin_m"] = _finite_or_none(out.get("margin_m"))
    cp = out.get("closest_pair")
    if isinstance(cp, Mapping):
        cp_clean = dict(cp)
        cp_clean["distance_m"] = _finite_or_none(cp_clean.get("distance_m"))
        cp_clean["distance_mm"] = _finite_or_none(cp_clean.get("distance_mm"))
        out["closest_pair"] = cp_clean
    return out


class WebUISession:
    """Thread-safe stateful session managing the active robot and IK controller."""

    def __init__(self, initial_robot: str = "cobot_6dof") -> None:
        self._lock = threading.RLock()
        self._tmp_dir_obj = tempfile.TemporaryDirectory(prefix="platform_ik_webui_")
        self._tmp_dir = Path(self._tmp_dir_obj.name)
        self._urdf_cache: dict[str, Path] = {}
        self._rng = np.random.default_rng()

        bench = _load_bench_module()
        self._archetype_names: tuple[str, ...] = tuple(bench.ARCHETYPE_NAMES)
        self._archetype_specs: dict[str, Any] = dict(bench.get_archetype_specs())

        self.robot_id: str = ""
        self.source: str = "builtin"
        self.source_path: str = ""
        self.profile: RobotProfile
        self.controller: UniversalIKController
        self.collision_model: CollisionModel
        self.motion_planner: NaturalMotionPlanner
        self.collision_enabled: bool = True
        self.obstacle_preset: str = "none"
        self.default_task_mode: str = "pose"
        self.current_task_mode: str = "pose"

        if initial_robot in self._archetype_specs:
            self.load_robot(robot=initial_robot)
        elif Path(initial_robot).is_file():
            self.load_robot(path=initial_robot)
        else:
            self.load_robot(robot="cobot_6dof")

    def close(self) -> None:
        with self._lock:
            self._tmp_dir_obj.cleanup()

    def _get_builtin_urdf(self, name: str) -> Path:
        cached = self._urdf_cache.get(name)
        if cached is not None and cached.is_file():
            return cached
        bench = _load_bench_module()
        urdf_path = bench.write_archetype_urdf(name, self._tmp_dir)
        self._urdf_cache[name] = urdf_path
        return urdf_path

    def list_robots(self) -> dict[str, Any]:
        with self._lock:
            items = []
            for name in self._archetype_names:
                spec = self._archetype_specs[name]
                items.append(
                    {
                        "name": spec.name,
                        "dof": int(spec.dof),
                        "default_task_mode": str(spec.default_task_mode),
                        "end_effectors": [ee for ee, _ in spec.ee_frames],
                        "has_prismatic": bool(spec.has_prismatic),
                        "is_coupled": bool(spec.is_coupled),
                    }
                )
            return {
                "robots": items,
                "control_modes": [m.value for m in ControlMode],
                "task_modes": list(TASK_MODES),
                "obstacles": list(_OBSTACLE_PRESETS),
                "current": self._robot_metadata(),
            }

    def _robot_metadata(self) -> dict[str, Any]:
        kin = self.controller.kinematics
        ee_by_joint: dict[str, list[str]] = {n: [] for n in kin.active_joint_names}
        for ee_name, jnames in kin.ee_joint_names.items():
            for jn in jnames:
                ee_by_joint[jn].append(ee_name)

        joints = []
        for jn in kin.active_joint_names:
            idx = kin.joint_q_indices[jn]
            jtype = kin.joint_types[jn]
            is_pris = bool(kin.prismatic_mask[idx])
            lo = float(kin.lower_limits[idx])
            hi = float(kin.upper_limits[idx])
            if kin.continuous_mask[idx]:
                lo, hi = -math.pi, math.pi
            joints.append(
                {
                    "name": jn,
                    "index": int(idx),
                    "type": jtype,
                    "unit": "m" if is_pris else "rad",
                    "lower": lo,
                    "upper": hi,
                    "nominal": float(kin.nominal_q[idx]),
                    "velocity_limit": float(kin.velocity_limits[idx]),
                    "ee_chains": ee_by_joint[jn],
                }
            )

        return {
            "id": self.robot_id,
            "source": self.source,
            "source_path": self.source_path,
            "morphology": self.profile.morphology,
            "base_frame": kin.config.base_frame,
            "dof": int(kin.nq),
            "default_task_mode": self.default_task_mode,
            "task_mode": self.current_task_mode,
            "end_effectors": [
                {
                    "name": ee.name,
                    "frame_name": ee.frame_name,
                    "task_mode": ee.task_mode,
                    "joints": list(kin.ee_joint_names[ee.name]),
                }
                for ee in kin.config.end_effectors
            ],
            "ee_groups": [list(g) for g in kin.ee_groups],
            "joints": joints,
        }

    def _build_obstacle_body(self, preset: str) -> CollisionBody | None:
        if preset == "none":
            return None
        kin = self.controller.kinematics
        q_nom = kin.nominal_q
        skel = self._compute_skeleton(q_nom)
        ee_positions = [np.asarray(f["pos"], dtype=float) for f in skel["ee_frames"].values()]
        if not ee_positions:
            ee_positions = [np.array([0.4, 0.0, 0.3], dtype=float)]
        ee_mean = np.mean(ee_positions, axis=0)
        xy_norm = float(np.linalg.norm(ee_mean[:2]))
        dir_xy = ee_mean[:2] / xy_norm if xy_norm > 0.05 else np.array([1.0, 0.0], dtype=float)
        lat_xy = np.array([-dir_xy[1], dir_xy[0]], dtype=float)

        if preset == "front_box":
            if len(ee_positions) >= 2:
                center = np.array(
                    [
                        max(0.26, float(ee_mean[0])),
                        float(ee_mean[1]),
                        max(0.18, float(ee_mean[2])),
                    ],
                    dtype=float,
                )
                half_extents = np.array([0.055, 0.055, 0.09], dtype=float)
            else:
                r_xy = max(0.26, xy_norm * 0.85)
                c_xy = dir_xy * r_xy + lat_xy * 0.16
                center = np.array([float(c_xy[0]), float(c_xy[1]), max(0.14, float(ee_mean[2]))], dtype=float)
                half_extents = np.array([0.06, 0.06, 0.09], dtype=float)

            for _ in range(14):
                cand = CollisionBody(
                    name="obstacle_front_box",
                    primitive=Box(center=center.copy(), half_extents=half_extents),
                    frame_name="world",
                    is_obstacle=True,
                    category="obstacle",
                )
                rep = self.collision_model.with_obstacles([cand]).check(q_nom)
                if not rep.in_collision and rep.min_clearance_m >= 0.03:
                    return cand
                if len(ee_positions) >= 2:
                    center[0] += 0.04
                else:
                    center[:2] += lat_xy * 0.04 + dir_xy * 0.02
            return CollisionBody(
                name="obstacle_front_box",
                primitive=Box(center=center, half_extents=half_extents),
                frame_name="world",
                is_obstacle=True,
                category="obstacle",
            )

        if preset == "table":
            ee_min_z = min(float(p[2]) for p in ee_positions)
            z_top = min(0.28, ee_min_z - 0.10)
            half_extents = np.array([0.36, 0.48, 0.025], dtype=float)
            r_center = max(0.58, xy_norm + 0.14)
            c_xy = dir_xy * r_center
            center = np.array([float(c_xy[0]), float(c_xy[1]), float(z_top - 0.025)], dtype=float)

            for _ in range(16):
                cand = CollisionBody(
                    name="obstacle_table",
                    primitive=Box(center=center.copy(), half_extents=half_extents),
                    frame_name="world",
                    is_obstacle=True,
                    category="obstacle",
                )
                rep = self.collision_model.with_obstacles([cand]).check(q_nom)
                if not rep.in_collision and rep.min_clearance_m >= 0.03:
                    return cand
                center[2] -= 0.04
            return CollisionBody(
                name="obstacle_table",
                primitive=Box(center=center, half_extents=half_extents),
                frame_name="world",
                is_obstacle=True,
                category="obstacle",
            )

        return None

    def _apply_obstacle_preset(self, preset: str) -> None:
        self.obstacle_preset = _normalize_obstacle_preset(preset)
        self.collision_model.clear_obstacles()
        obs = self._build_obstacle_body(self.obstacle_preset)
        if obs is not None:
            self.collision_model.add_obstacle(obs)

    def _sync_controller_collision(self) -> None:
        q_cur = self.controller.state_q.copy()
        col = self.collision_model if self.collision_enabled else None
        self.controller = self.profile.create_controller(collision_model=col)
        self.controller.reset(q_cur)
        self.motion_planner = NaturalMotionPlanner(
            self.controller.position_ik,
            collision_model=self.collision_model,
            config=NaturalMotionConfig(),
            velocity_ik=self.controller.velocity_ik,
            control_spec=self.controller.control_spec,
        )

    def _apply_collision_options(
        self,
        *,
        collision_enabled: Any = None,
        obstacle: Any = None,
    ) -> bool:
        need_sync = False
        if collision_enabled is not None:
            flag = _parse_bool_flag(collision_enabled, name="collision_enabled")
            if flag != self.collision_enabled:
                self.collision_enabled = flag
                need_sync = True
        if obstacle is not None:
            norm = _normalize_obstacle_preset(obstacle)
            if norm != self.obstacle_preset:
                self._apply_obstacle_preset(norm)
        if need_sync:
            self._sync_controller_collision()
        return self.collision_enabled

    def _compute_collision_payload(self, q: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
        geom = _sanitize_wireframe_geometry(self.collision_model.wireframe_geometry(q))
        cp = geom.get("closest_pair")
        min_clr_mm = _finite_or_none(geom.get("min_clearance_mm"))
        margin_m = _finite_or_none(geom.get("margin_m"))
        margin_mm = margin_m * 1000.0 if margin_m is not None else 15.0

        worst_pair: str | None = None
        witness_a: list[float] | None = None
        witness_b: list[float] | None = None
        if isinstance(cp, Mapping):
            worst_pair = f"{cp['body_a']} / {cp['body_b']}"
            witness_a = [float(v) for v in cp["point_a"]]
            witness_b = [float(v) for v in cp["point_b"]]

        readout = {
            "enabled": bool(self.collision_enabled),
            "obstacle": self.obstacle_preset,
            "in_collision": bool(geom.get("in_collision", False)),
            "min_clearance_mm": min_clr_mm,
            "margin_mm": float(margin_mm),
            "worst_pair": worst_pair,
            "witness_a": witness_a,
            "witness_b": witness_b,
        }
        return readout, geom

    def set_collision(
        self,
        *,
        collision_enabled: Any = None,
        obstacle: Any = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._apply_collision_options(collision_enabled=collision_enabled, obstacle=obstacle)
            return self._build_state_response(self.controller.state_q)

    def load_robot(
        self,
        *,
        robot: str | None = None,
        path: str | None = None,
        task_mode: str | None = None,
        base_frame: str | None = None,
        ee_frames: str | Sequence[str] | Mapping[str, str] | None = None,
        collision_enabled: Any = None,
        obstacle: Any = None,
    ) -> dict[str, Any]:
        with self._lock:
            if task_mode is not None:
                validate_task_mode(task_mode)

            if robot is not None and str(robot).strip():
                rname = str(robot).strip()
                if rname not in self._archetype_specs:
                    raise ValueError(
                        f"Unknown built-in robot '{rname}'. Available: {list(self._archetype_names)}"
                    )
                spec = self._archetype_specs[rname]
                urdf_path = self._get_builtin_urdf(rname)
                ee_map = {ee_name: frame_name for ee_name, frame_name in spec.ee_frames}
                effective_mode = task_mode or spec.default_task_mode
                profile = infer_profile_from_urdf(
                    urdf_path,
                    name=rname,
                    base_frame=spec.base_frame,
                    ee_frames=ee_map,
                    task_mode=effective_mode,
                    nominal_positions=spec.nominal_positions,
                    control_dt=0.02,
                )
                if spec.wrap_full_turn:
                    pos_cfg = replace(profile.position_config, wrap_full_turn_joints=True)
                    profile = replace(profile, position_config=pos_cfg)
                self.robot_id = rname
                self.source = "builtin"
                self.source_path = str(urdf_path)
                self.default_task_mode = spec.default_task_mode
                self.current_task_mode = effective_mode
            elif path is not None and str(path).strip():
                file_path = Path(str(path).strip()).expanduser()
                if not file_path.is_file():
                    raise FileNotFoundError(f"Robot file not found: {file_path}")
                if file_path.suffix.lower() == ".json":
                    raw_json = json.loads(file_path.read_text(encoding="utf-8"))
                    if isinstance(raw_json, Mapping) and "robot_config" in raw_json:
                        profile = RobotProfile.from_json(file_path)
                    else:
                        rcfg = RobotConfig.from_json(file_path)
                        inferred = infer_profile_from_urdf(
                            rcfg.urdf_path,
                            name=file_path.stem,
                            base_frame=rcfg.base_frame,
                            ee_frames={ee.name: ee.frame_name for ee in rcfg.end_effectors},
                            task_mode=task_mode or rcfg.end_effectors[0].task_mode,
                            locked_joint_positions=rcfg.locked_joint_positions,
                            nominal_positions=rcfg.nominal_positions,
                            control_dt=0.02,
                        )
                        profile = replace(
                            inferred,
                            robot_config=rcfg,
                            task_mode=task_mode or rcfg.end_effectors[0].task_mode,
                        )
                else:
                    profile = infer_profile_from_urdf(
                        file_path,
                        base_frame=base_frame or None,
                        ee_frames=ee_frames,
                        task_mode=task_mode,
                        control_dt=0.02,
                    )
                self.robot_id = profile.name
                self.source = "file"
                self.source_path = str(file_path.resolve())
                self.default_task_mode = profile.task_mode
                self.current_task_mode = task_mode or profile.task_mode
            else:
                raise ValueError("Specify either 'robot' (built-in name) or 'path' (local URDF/JSON)")

            if collision_enabled is not None:
                self.collision_enabled = _parse_bool_flag(collision_enabled, name="collision_enabled")
            if obstacle is not None:
                self.obstacle_preset = _normalize_obstacle_preset(obstacle)

            self.profile = profile
            self.controller = profile.create_controller()
            self.controller.reset(self.controller.kinematics.nominal_q)
            kin = self.controller.kinematics
            self.collision_model = CollisionModel.from_kinematics(
                kin,
                urdf_path=kin.config.urdf_path,
            )
            self._apply_obstacle_preset(self.obstacle_preset)
            self._sync_controller_collision()
            q_cur = self.controller.state_q
            return self._build_state_response(q_cur)

    def _parse_q(self, raw_q: Any, *, clip_to_limits: bool = True) -> np.ndarray:
        kin = self.controller.kinematics
        if isinstance(raw_q, Mapping):
            q_vec = kin.q_from_dict(raw_q, default_q=self.controller.state_q, require_all=False)
        else:
            q_vec = np.asarray(raw_q, dtype=float).reshape(-1)
            if q_vec.shape != (kin.nq,) or not np.isfinite(q_vec).all():
                raise ValueError(f"q must contain {kin.nq} finite values")
        if clip_to_limits:
            lo = self.controller.safety.lower_limits
            hi = self.controller.safety.upper_limits
            q_vec = np.clip(q_vec, lo, hi)
        return q_vec

    def _compute_limit_margin(self, q: np.ndarray) -> float:
        kin = self.controller.kinematics
        finite_mask = (~kin.continuous_mask) & np.isfinite(kin.lower_limits) & np.isfinite(kin.upper_limits)
        if not np.any(finite_mask):
            return 0.0
        d_lo = q[finite_mask] - kin.lower_limits[finite_mask]
        d_hi = kin.upper_limits[finite_mask] - q[finite_mask]
        return float(np.min(np.minimum(d_lo, d_hi)))

    def _compute_skeleton(self, q: np.ndarray) -> dict[str, Any]:
        kin = self.controller.kinematics
        model = kin.model
        data = kin.get_data()
        pin.framesForwardKinematics(model, data, q)

        base_fid = kin.base_frame_id
        base_inv = data.oMf[base_fid].inverse()

        # Map each joint index to which EE chains use it.
        ee_by_joint_name: dict[str, list[str]] = {n: [] for n in kin.active_joint_names}
        for ee_name, jnames in kin.ee_joint_names.items():
            for jn in jnames:
                ee_by_joint_name[jn].append(ee_name)

        # Build frame-level edges by walking from each EE frame back to base_frame.
        edge_owners: dict[tuple[int, int], list[str]] = {}
        edge_order: list[tuple[int, int]] = []
        ee_frame_set = set(kin.ee_frame_ids.values())

        for ee_name, ee_fid in kin.ee_frame_ids.items():
            chain_fids: list[int] = []
            curr = int(ee_fid)
            visited: set[int] = set()
            while curr not in visited:
                visited.add(curr)
                chain_fids.append(curr)
                if curr == base_fid or curr == 0:
                    break
                nxt = int(model.frames[curr].parentFrame)
                if nxt == curr:
                    break
                curr = nxt
            chain_fids.reverse()
            for a, b in zip(chain_fids[:-1], chain_fids[1:]):
                key = (a, b)
                if key not in edge_owners:
                    edge_owners[key] = []
                    edge_order.append(key)
                if ee_name not in edge_owners[key]:
                    edge_owners[key].append(ee_name)

        all_pts: list[np.ndarray] = [np.zeros(3, dtype=float)]
        segments: list[dict[str, Any]] = []
        for a, b in edge_order:
            p_a = (base_inv * data.oMf[a]).translation
            p_b = (base_inv * data.oMf[b]).translation
            if float(np.linalg.norm(p_b - p_a)) < 1e-6:
                continue
            owners = edge_owners[(a, b)]
            ee_tag = owners[0] if len(owners) == 1 else "shared"
            kind = "tool" if b in ee_frame_set else "link"
            segments.append(
                {
                    "from": [float(p_a[0]), float(p_a[1]), float(p_a[2])],
                    "to": [float(p_b[0]), float(p_b[1]), float(p_b[2])],
                    "ee": ee_tag,
                    "kind": kind,
                }
            )
            all_pts.append(p_a)
            all_pts.append(p_b)

        joints: list[dict[str, Any]] = []
        for jn in kin.active_joint_names:
            jid = kin.joint_ids[jn]
            q_idx = kin.joint_q_indices[jn]
            rel = base_inv * data.oMi[jid]
            p = rel.translation
            all_pts.append(p)
            joints.append(
                {
                    "name": jn,
                    "type": kin.joint_types[jn],
                    "pos": [float(p[0]), float(p[1]), float(p[2])],
                    "ee_chains": ee_by_joint_name[jn],
                    "value": float(q[q_idx]),
                }
            )

        ee_frames: dict[str, dict[str, Any]] = {}
        for ee_name, ee_fid in kin.ee_frame_ids.items():
            rel = base_inv * data.oMf[ee_fid]
            pose = Pose.from_se3(rel)
            all_pts.append(pose.position)
            ee_frames[ee_name] = _serialize_pose(pose)

        pts_arr = np.vstack(all_pts)
        b_min = np.min(pts_arr, axis=0)
        b_max = np.max(pts_arr, axis=0)
        center = 0.5 * (b_min + b_max)
        radius = max(0.35, float(np.linalg.norm(b_max - b_min)) * 0.6)

        return {
            "segments": segments,
            "joints": joints,
            "ee_frames": ee_frames,
            "bounds": {
                "min": [float(b_min[0]), float(b_min[1]), float(b_min[2])],
                "max": [float(b_max[0]), float(b_max[1]), float(b_max[2])],
                "center": [float(center[0]), float(center[1]), float(center[2])],
                "radius": float(radius),
            },
        }

    def _build_state_response(self, q: np.ndarray) -> dict[str, Any]:
        kin = self.controller.kinematics
        skeleton = self._compute_skeleton(q)
        collision, collision_geometry = self._compute_collision_payload(q)
        return {
            "robot": self._robot_metadata(),
            "q": [float(x) for x in q],
            "joint_positions": kin.q_to_dict(q),
            "ee_poses": skeleton["ee_frames"],
            "skeleton": skeleton,
            "limit_margin": self._compute_limit_margin(q),
            "collision_enabled": bool(self.collision_enabled),
            "obstacle": self.obstacle_preset,
            "collision": collision,
            "collision_geometry": collision_geometry,
        }

    def compute_fk(
        self,
        *,
        q: Any = None,
        reset: bool = False,
        collision_enabled: Any = None,
        obstacle: Any = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._apply_collision_options(collision_enabled=collision_enabled, obstacle=obstacle)
            kin = self.controller.kinematics
            if reset:
                q_vec = kin.nominal_q.copy()
                self.controller.reset(q_vec)
            elif q is not None:
                q_vec = self._parse_q(q, clip_to_limits=True)
                self.controller.reset(q_vec)
            else:
                q_vec = self.controller.state_q
            return self._build_state_response(q_vec)

    def _parse_targets(self, raw_targets: Any) -> dict[str, Pose]:
        if not isinstance(raw_targets, Mapping) or not raw_targets:
            raise ValueError("targets must be a non-empty mapping of ee_name -> pose")
        kin = self.controller.kinematics
        parsed: dict[str, Pose] = {}
        for ee_name, raw_pose in raw_targets.items():
            if ee_name not in kin.ee_frame_ids:
                raise ValueError(
                    f"Unknown end-effector '{ee_name}'. Expected one of: {list(kin.ee_frame_ids.keys())}"
                )
            parsed[ee_name] = _parse_single_pose(raw_pose, name=f"targets[{ee_name}]")
        return parsed

    def _parse_twists(self, raw_twists: Any) -> dict[str, Twist]:
        if not isinstance(raw_twists, Mapping) or not raw_twists:
            raise ValueError("twists must be a non-empty mapping of ee_name -> twist")
        kin = self.controller.kinematics
        parsed: dict[str, Twist] = {}
        for ee_name, raw_tw in raw_twists.items():
            if ee_name not in kin.ee_frame_ids:
                raise ValueError(
                    f"Unknown end-effector '{ee_name}'. Expected one of: {list(kin.ee_frame_ids.keys())}"
                )
            parsed[ee_name] = _parse_single_twist(raw_tw, name=f"twists[{ee_name}]")
        return parsed

    def _evaluate_errors(
        self,
        q: np.ndarray,
        targets: Mapping[str, Pose],
        task_mode: str,
    ) -> tuple[float, float, dict[str, dict[str, float]]]:
        kin = self.controller.kinematics
        actual = kin.forward_kinematics(q, ee_names=tuple(targets.keys()))
        max_pos_mm = 0.0
        max_ori_deg = 0.0
        per_ee: dict[str, dict[str, float]] = {}

        for ee_name, tgt in targets.items():
            cur = actual[ee_name]
            if task_mode == "orientation_only":
                pos_mm = 0.0
            else:
                pos_mm = float(np.linalg.norm(cur.position - tgt.position)) * 1000.0

            if task_mode == "position_only":
                ori_deg = 0.0
            elif task_mode == "axis_free":
                cos_a = float(np.clip(np.dot(cur.rotation[:, 2], tgt.rotation[:, 2]), -1.0, 1.0))
                ori_deg = math.degrees(math.acos(cos_a))
            elif task_mode == "position_yaw":
                yaw_err, _ = base_yaw_residual_and_jac(cur.rotation, tgt.rotation)
                ori_deg = math.degrees(abs(yaw_err))
            else:
                ori_deg = math.degrees(float(np.linalg.norm(pin.log3(tgt.rotation @ cur.rotation.T))))

            max_pos_mm = max(max_pos_mm, pos_mm)
            max_ori_deg = max(max_ori_deg, ori_deg)
            per_ee[ee_name] = {"pos_err_mm": pos_mm, "ori_err_deg": ori_deg}

        return max_pos_mm, max_ori_deg, per_ee

    def solve(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            use_collision = self._apply_collision_options(
                collision_enabled=payload.get("collision_enabled"),
                obstacle=payload.get("obstacle"),
            )
            mode = ControlMode.coerce(payload.get("control_mode", payload.get("mode", "position")))
            task_mode = payload.get("task_mode")
            if task_mode is not None:
                task_mode = validate_task_mode(str(task_mode))
                self.current_task_mode = task_mode
            else:
                task_mode = self.current_task_mode

            if mode == ControlMode.TRAJECTORY:
                return self.plan_trajectory(payload)

            kin = self.controller.kinematics
            q_cur = self._parse_q(payload["q"], clip_to_limits=True) if payload.get("q") is not None else self.controller.state_q
            dt = float(payload.get("dt", self.controller.control_spec.control_dt))
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError("dt must be positive and finite")

            raw_targets = payload.get("targets")
            raw_twists = payload.get("twists")

            if mode == ControlMode.POSITION:
                targets = self._parse_targets(raw_targets)
                t0 = time.perf_counter()
                safe_lo = self.controller.safety.lower_limits
                safe_hi = self.controller.safety.upper_limits
                has_custom_limits = bool(self.controller.control_spec.position_limits)
                lim_kwargs: dict[str, Any] = {}
                if has_custom_limits:
                    lim_kwargs["lower_limits_override"] = safe_lo
                    lim_kwargs["upper_limits_override"] = safe_hi
                if use_collision:
                    nat_res = self.motion_planner.solve_natural_ik(
                        targets,
                        q_init=q_cur,
                        check_collision=True,
                        task_mode=task_mode,
                        **lim_kwargs,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    success = bool(nat_res.success)
                    q_out = nat_res.q.copy() if (success and np.isfinite(nat_res.q).all()) else q_cur.copy()
                    msg = nat_res.message
                    iters = (
                        int(nat_res.ik_result.iterations)
                        if nat_res.ik_result is not None
                        else int(nat_res.candidates_evaluated)
                    )
                else:
                    ik_res = self.controller.position_ik.solve(
                        targets,
                        q_init=q_cur,
                        task_mode=task_mode,
                        **lim_kwargs,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    success = bool(ik_res.success)
                    q_out = ik_res.q.copy() if (success and np.isfinite(ik_res.q).all()) else q_cur.copy()
                    msg = ik_res.message
                    iters = int(ik_res.iterations)

                if success:
                    q_out = np.clip(q_out, safe_lo, safe_hi)
                    self.controller.reset(q_out)
                dq = q_out - q_cur
                qd = np.zeros(kin.nq, dtype=float)
                pos_err_mm, ori_err_deg, per_ee = self._evaluate_errors(q_out, targets, task_mode)
                skeleton = self._compute_skeleton(q_out)
                collision, collision_geometry = self._compute_collision_payload(q_out)
                return {
                    "success": success,
                    "status": "OK" if success else "FAIL",
                    "control_mode": mode.value,
                    "task_mode": task_mode,
                    "message": msg,
                    "solve_time_ms": float(elapsed_ms),
                    "iterations": iters,
                    "pos_err_mm": float(pos_err_mm),
                    "ori_err_deg": float(ori_err_deg),
                    "per_ee_errors": per_ee,
                    "limit_margin": self._compute_limit_margin(q_out),
                    "clamped": False,
                    "clamp_reasons": [],
                    "scale": 1.0,
                    "dt": dt,
                    "q": [float(x) for x in q_out],
                    "joint_positions": kin.q_to_dict(q_out),
                    "joint_velocities": kin.q_to_dict(qd),
                    "joint_deltas": kin.q_to_dict(dq),
                    "ee_poses": skeleton["ee_frames"],
                    "skeleton": skeleton,
                    "collision_enabled": bool(self.collision_enabled),
                    "obstacle": self.obstacle_preset,
                    "collision": collision,
                    "collision_geometry": collision_geometry,
                }

            if mode == ControlMode.VELOCITY:
                if raw_twists is not None:
                    twists = self._parse_twists(raw_twists)
                    targets = None
                elif raw_targets is not None:
                    targets = self._parse_targets(raw_targets)
                    twists = None
                else:
                    raise ValueError("velocity mode requires 'targets' or 'twists'")

                cmd = self.controller.step_velocity(
                    twists=twists,
                    targets=targets,
                    q_measured=q_cur,
                    dt=dt,
                    task_mode=task_mode,
                )
                if targets is not None:
                    pos_err_mm, ori_err_deg, per_ee = self._evaluate_errors(cmd.q, targets, task_mode)
                else:
                    pos_err_mm, ori_err_deg, per_ee = 0.0, 0.0, {}
                skeleton = self._compute_skeleton(cmd.q)
                collision, collision_geometry = self._compute_collision_payload(cmd.q)
                scale = float(cmd.velocity_result.scale) if cmd.velocity_result is not None else 1.0
                return {
                    "success": bool(cmd.success),
                    "status": "OK" if cmd.success else "FAIL",
                    "control_mode": mode.value,
                    "task_mode": task_mode,
                    "message": cmd.message,
                    "solve_time_ms": float(cmd.solve_time_s * 1000.0),
                    "iterations": None,
                    "pos_err_mm": float(pos_err_mm),
                    "ori_err_deg": float(ori_err_deg),
                    "per_ee_errors": per_ee,
                    "limit_margin": self._compute_limit_margin(cmd.q),
                    "clamped": bool(cmd.clamped),
                    "clamp_reasons": list(cmd.clamp_reasons),
                    "scale": scale,
                    "dt": dt,
                    "q": [float(x) for x in cmd.q],
                    "joint_positions": cmd.joint_positions,
                    "joint_velocities": cmd.joint_velocities,
                    "joint_deltas": cmd.joint_deltas,
                    "ee_poses": skeleton["ee_frames"],
                    "skeleton": skeleton,
                    "collision_enabled": bool(self.collision_enabled),
                    "obstacle": self.obstacle_preset,
                    "collision": collision,
                    "collision_geometry": collision_geometry,
                }

            if mode == ControlMode.DELTA_POSITION:
                if raw_targets is not None:
                    targets = self._parse_targets(raw_targets)
                    twists = None
                elif raw_twists is not None:
                    twists = self._parse_twists(raw_twists)
                    targets = None
                else:
                    raise ValueError("delta_position mode requires 'targets' or 'twists'")

                cmd = self.controller.step_delta_position(
                    targets=targets,
                    twists=twists,
                    q_measured=q_cur,
                    dt=dt,
                    task_mode=task_mode,
                )
                if targets is not None:
                    pos_err_mm, ori_err_deg, per_ee = self._evaluate_errors(cmd.q, targets, task_mode)
                else:
                    pos_err_mm, ori_err_deg, per_ee = 0.0, 0.0, {}
                skeleton = self._compute_skeleton(cmd.q)
                collision, collision_geometry = self._compute_collision_payload(cmd.q)
                iters = int(cmd.ik_result.iterations) if cmd.ik_result is not None else None
                return {
                    "success": bool(cmd.success),
                    "status": "OK" if cmd.success else "FAIL",
                    "control_mode": mode.value,
                    "task_mode": task_mode,
                    "message": cmd.message,
                    "solve_time_ms": float(cmd.solve_time_s * 1000.0),
                    "iterations": iters,
                    "pos_err_mm": float(pos_err_mm),
                    "ori_err_deg": float(ori_err_deg),
                    "per_ee_errors": per_ee,
                    "limit_margin": self._compute_limit_margin(cmd.q),
                    "clamped": bool(cmd.clamped),
                    "clamp_reasons": list(cmd.clamp_reasons),
                    "scale": 1.0,
                    "dt": dt,
                    "q": [float(x) for x in cmd.q],
                    "joint_positions": cmd.joint_positions,
                    "joint_velocities": cmd.joint_velocities,
                    "joint_deltas": cmd.joint_deltas,
                    "ee_poses": skeleton["ee_frames"],
                    "skeleton": skeleton,
                    "collision_enabled": bool(self.collision_enabled),
                    "obstacle": self.obstacle_preset,
                    "collision": collision,
                    "collision_geometry": collision_geometry,
                }

            raise ValueError(f"Unsupported control_mode: {mode}")

    def sample_random(self, *, seed: int | None = None) -> dict[str, Any]:
        with self._lock:
            kin = self.controller.kinematics
            rng = np.random.default_rng(seed) if seed is not None else self._rng

            low = kin.lower_limits.copy()
            high = kin.upper_limits.copy()
            low[kin.continuous_mask] = -math.pi
            high[kin.continuous_mask] = math.pi
            span = high - low
            is_rev = kin.revolute_mask
            margin = np.where(is_rev, np.minimum(0.08, 0.1 * span), np.minimum(0.02, 0.1 * span))
            safe_lo = np.minimum(low + margin, kin.nominal_q)
            safe_hi = np.maximum(high - margin, kin.nominal_q)

            amp = np.where(is_rev, np.minimum(0.75, 0.35 * span), np.minimum(0.30, 0.35 * span))
            q_sample = kin.nominal_q.copy()
            attempts = 20 if self.collision_enabled else 1
            for _ in range(attempts):
                cand = np.clip(kin.nominal_q + rng.uniform(-amp, amp), safe_lo, safe_hi)
                # Avoid exact elbow singularity on SCARA.
                if self.robot_id == "scara_4dof" and kin.nq >= 2 and abs(cand[1]) < 0.25:
                    cand[1] = math.copysign(0.45, cand[1] if cand[1] != 0.0 else 1.0)
                q_sample = cand
                if not self.collision_enabled or self.collision_model.is_collision_free(cand):
                    break

            poses = kin.forward_kinematics(q_sample)
            serialized = {ee: _serialize_pose(p) for ee, p in poses.items()}
            return {
                "q_sample": [float(x) for x in q_sample],
                "joint_positions": kin.q_to_dict(q_sample),
                "targets": serialized,
            }

    def plan_motion(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._apply_collision_options(
                collision_enabled=payload.get("collision_enabled"),
                obstacle=payload.get("obstacle"),
            )
            if payload.get("check_collision") is not None:
                use_collision = _parse_bool_flag(payload["check_collision"], name="check_collision")
            else:
                use_collision = self.collision_enabled

            kin = self.controller.kinematics
            raw_waypoints = payload.get("waypoints")
            raw_targets = payload.get("targets")
            if raw_waypoints is not None:
                if not isinstance(raw_waypoints, Sequence) or isinstance(raw_waypoints, (str, bytes)) or not raw_waypoints:
                    raise ValueError("waypoints must be a non-empty list of target mappings")
                parsed_wps = [self._parse_targets(wp) for wp in raw_waypoints]
                targets_arg: Any = parsed_wps if len(parsed_wps) > 1 else parsed_wps[0]
            elif raw_targets is not None:
                parsed_wps = [self._parse_targets(raw_targets)]
                targets_arg = parsed_wps[0]
            else:
                raise ValueError("plan_motion requires 'targets' or 'waypoints'")

            task_mode = payload.get("task_mode")
            if task_mode is not None:
                task_mode = validate_task_mode(str(task_mode))
                self.current_task_mode = task_mode
            else:
                task_mode = self.current_task_mode

            q_start = (
                self._parse_q(payload["q_start"], clip_to_limits=True)
                if payload.get("q_start") is not None
                else (
                    self._parse_q(payload["q"], clip_to_limits=True)
                    if payload.get("q") is not None
                    else self.controller.state_q
                )
            )
            dt = float(payload.get("dt", 0.02))
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError("dt must be positive and finite")

            rng_seed_raw = payload.get("rng_seed")
            rng_seed = int(rng_seed_raw) if rng_seed_raw is not None else None

            t0 = time.perf_counter()
            plan = self.motion_planner.plan_motion(
                q_start,
                targets_arg,
                dt=dt,
                check_collision=use_collision,
                rng_seed=rng_seed,
                task_mode=task_mode,
            )
            solve_ms = (time.perf_counter() - t0) * 1000.0

            if not plan.success or not plan.points:
                skeleton = self._compute_skeleton(q_start)
                collision, collision_geometry = self._compute_collision_payload(q_start)
                min_clr = _finite_or_none(plan.min_clearance_m)
                return {
                    "success": False,
                    "status": "FAIL",
                    "control_mode": "plan_motion",
                    "task_mode": task_mode,
                    "message": plan.message,
                    "solve_ms": float(solve_ms),
                    "solve_time_ms": float(solve_ms),
                    "detour_used": bool(plan.detour_used),
                    "duration_s": 0.0,
                    "dt": dt,
                    "num_points": 0,
                    "min_clearance_mm": min_clr * 1000.0 if min_clr is not None else None,
                    "in_collision": bool(plan.in_collision),
                    "max_vel_ratio": float(plan.max_vel_ratio),
                    "max_acc_ratio": float(plan.max_acc_ratio),
                    "max_jerk_ratio": float(plan.max_jerk_ratio),
                    "pos_err_mm": 0.0,
                    "ori_err_deg": 0.0,
                    "limit_margin": self._compute_limit_margin(q_start),
                    "collision_enabled": bool(self.collision_enabled),
                    "obstacle": self.obstacle_preset,
                    "collision": collision,
                    "collision_geometry": collision_geometry,
                    "points": [],
                    "ee_paths": {},
                    "q": [float(x) for x in q_start],
                    "joint_positions": kin.q_to_dict(q_start),
                    "ee_poses": skeleton["ee_frames"],
                    "skeleton": skeleton,
                }

            all_pts = plan.points
            max_frames = 240
            if len(all_pts) <= max_frames:
                indices = list(range(len(all_pts)))
            else:
                idx_arr = np.linspace(0, len(all_pts) - 1, max_frames, dtype=int)
                indices = sorted(set(int(i) for i in idx_arr) | {0, len(all_pts) - 1})

            ee_names = list(kin.ee_frame_ids.keys())
            ee_paths: dict[str, list[list[float]]] = {ee: [] for ee in ee_names}
            frames: list[dict[str, Any]] = []
            for idx in indices:
                pt = all_pts[idx]
                skel = self._compute_skeleton(pt.q)
                col_f, geom_f = self._compute_collision_payload(pt.q)
                for ee in ee_names:
                    ee_paths[ee].append(skel["ee_frames"][ee]["pos"])
                frames.append(
                    {
                        "index": int(idx),
                        "time_s": float(pt.time_s),
                        "q": [float(x) for x in pt.q],
                        "joint_positions": pt.joint_positions,
                        "ee_poses": skel["ee_frames"],
                        "skeleton": skel,
                        "collision": col_f,
                        "collision_geometry": geom_f,
                        "min_clearance_mm": col_f["min_clearance_mm"],
                    }
                )

            q_final = np.asarray(plan.q_goal, dtype=float)
            self.controller.reset(q_final)
            last_wp = parsed_wps[-1]
            pos_err_mm, ori_err_deg, per_ee = self._evaluate_errors(q_final, last_wp, task_mode)
            final_frame = frames[-1]
            min_clr = _finite_or_none(plan.min_clearance_m)

            return {
                "success": True,
                "status": "OK",
                "control_mode": "plan_motion",
                "task_mode": task_mode,
                "message": plan.message,
                "solve_ms": float(solve_ms),
                "solve_time_ms": float(solve_ms),
                "detour_used": bool(plan.detour_used),
                "duration_s": float(plan.duration_s),
                "dt": dt,
                "num_points": len(all_pts),
                "min_clearance_mm": min_clr * 1000.0 if min_clr is not None else None,
                "in_collision": bool(plan.in_collision),
                "max_vel_ratio": float(plan.max_vel_ratio),
                "max_acc_ratio": float(plan.max_acc_ratio),
                "max_jerk_ratio": float(plan.max_jerk_ratio),
                "pos_err_mm": float(pos_err_mm),
                "ori_err_deg": float(ori_err_deg),
                "per_ee_errors": per_ee,
                "limit_margin": self._compute_limit_margin(q_final),
                "collision_enabled": bool(self.collision_enabled),
                "obstacle": self.obstacle_preset,
                "collision": final_frame["collision"],
                "collision_geometry": final_frame["collision_geometry"],
                "points": frames,
                "ee_paths": ee_paths,
                "q": [float(x) for x in q_final],
                "joint_positions": kin.q_to_dict(q_final),
                "ee_poses": final_frame["ee_poses"],
                "skeleton": final_frame["skeleton"],
            }

    def plan_trajectory(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._apply_collision_options(
                collision_enabled=payload.get("collision_enabled"),
                obstacle=payload.get("obstacle"),
            )
            kin = self.controller.kinematics
            raw_waypoints = payload.get("waypoints")
            if raw_waypoints is None and payload.get("targets") is not None:
                raw_waypoints = [payload["targets"]]
            if not isinstance(raw_waypoints, Sequence) or isinstance(raw_waypoints, (str, bytes)) or not raw_waypoints:
                raise ValueError("waypoints must be a non-empty list of target mappings")

            parsed_wps = [self._parse_targets(wp) for wp in raw_waypoints]
            task_mode = payload.get("task_mode")
            if task_mode is not None:
                task_mode = validate_task_mode(str(task_mode))
                self.current_task_mode = task_mode
            else:
                task_mode = self.current_task_mode

            q_start = (
                self._parse_q(payload["q_start"], clip_to_limits=True)
                if payload.get("q_start") is not None
                else (
                    self._parse_q(payload["q"], clip_to_limits=True)
                    if payload.get("q") is not None
                    else self.controller.state_q
                )
            )
            dt = float(payload.get("dt", self.controller.control_spec.control_dt))
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError("dt must be positive and finite")
            profile = str(payload.get("profile", payload.get("trajectory_profile", "quintic"))).strip().lower()
            if profile not in ("quintic", "trapezoidal"):
                raise ValueError(f"profile must be 'quintic' or 'trapezoidal', got {profile!r}")

            cmd = self.controller.plan_trajectory(
                parsed_wps,
                q_start=q_start,
                dt=dt,
                profile=profile,
                check_collision=self.collision_enabled,
                task_mode=task_mode,
            )

            if not cmd.success or not cmd.trajectory:
                skeleton = self._compute_skeleton(q_start)
                collision, collision_geometry = self._compute_collision_payload(q_start)
                return {
                    "success": False,
                    "status": "FAIL",
                    "control_mode": ControlMode.TRAJECTORY.value,
                    "task_mode": task_mode,
                    "profile": profile,
                    "message": cmd.message,
                    "solve_time_ms": float(cmd.solve_time_s * 1000.0),
                    "iterations": int(cmd.ik_result.iterations) if cmd.ik_result is not None else None,
                    "num_points": 0,
                    "duration_s": 0.0,
                    "dt": dt,
                    "detour_used": False,
                    "pos_err_mm": 0.0,
                    "ori_err_deg": 0.0,
                    "limit_margin": self._compute_limit_margin(q_start),
                    "clamped": False,
                    "clamp_reasons": [],
                    "points": [],
                    "ee_paths": {},
                    "q": [float(x) for x in q_start],
                    "joint_positions": kin.q_to_dict(q_start),
                    "ee_poses": skeleton["ee_frames"],
                    "skeleton": skeleton,
                    "collision_enabled": bool(self.collision_enabled),
                    "obstacle": self.obstacle_preset,
                    "collision": collision,
                    "collision_geometry": collision_geometry,
                }

            all_pts = cmd.trajectory
            max_frames = 240
            if len(all_pts) <= max_frames:
                indices = list(range(len(all_pts)))
            else:
                idx_arr = np.linspace(0, len(all_pts) - 1, max_frames, dtype=int)
                indices = sorted(set(int(i) for i in idx_arr) | {0, len(all_pts) - 1})

            ee_names = list(kin.ee_frame_ids.keys())
            ee_paths: dict[str, list[list[float]]] = {ee: [] for ee in ee_names}
            frames: list[dict[str, Any]] = []
            for idx in indices:
                pt = all_pts[idx]
                skel = self._compute_skeleton(pt.q)
                col_f, geom_f = self._compute_collision_payload(pt.q)
                for ee in ee_names:
                    ee_paths[ee].append(skel["ee_frames"][ee]["pos"])
                frames.append(
                    {
                        "index": int(idx),
                        "time_s": float(pt.time_s),
                        "q": [float(x) for x in pt.q],
                        "joint_positions": pt.joint_positions,
                        "ee_poses": skel["ee_frames"],
                        "skeleton": skel,
                        "collision": col_f,
                        "collision_geometry": geom_f,
                        "min_clearance_mm": col_f["min_clearance_mm"],
                    }
                )

            last_wp = parsed_wps[-1]
            pos_err_mm, ori_err_deg, per_ee = self._evaluate_errors(cmd.q, last_wp, task_mode)
            final_frame = frames[-1]
            final_skel = final_frame["skeleton"]
            duration_s = float(all_pts[-1].time_s)

            return {
                "success": True,
                "status": "OK",
                "control_mode": ControlMode.TRAJECTORY.value,
                "task_mode": task_mode,
                "profile": profile,
                "message": cmd.message,
                "solve_time_ms": float(cmd.solve_time_s * 1000.0),
                "iterations": int(cmd.ik_result.iterations) if cmd.ik_result is not None else None,
                "num_points": len(all_pts),
                "duration_s": duration_s,
                "dt": dt,
                "detour_used": "detour=yes" in str(cmd.message).lower(),
                "pos_err_mm": float(pos_err_mm),
                "ori_err_deg": float(ori_err_deg),
                "per_ee_errors": per_ee,
                "limit_margin": self._compute_limit_margin(cmd.q),
                "clamped": False,
                "clamp_reasons": [],
                "points": frames,
                "ee_paths": ee_paths,
                "q": [float(x) for x in cmd.q],
                "joint_positions": cmd.joint_positions,
                "joint_velocities": cmd.joint_velocities,
                "joint_deltas": cmd.joint_deltas,
                "ee_poses": final_skel["ee_frames"],
                "skeleton": final_skel,
                "collision_enabled": bool(self.collision_enabled),
                "obstacle": self.obstacle_preset,
                "collision": final_frame["collision"],
                "collision_geometry": final_frame["collision_geometry"],
            }


class IKWebServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a WebUISession."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        session: WebUISession | None = None,
        initial_robot: str = "cobot_6dof",
        quiet: bool = False,
    ) -> None:
        self.session = session or WebUISession(initial_robot=initial_robot)
        self.quiet = quiet
        super().__init__(server_address, _IKRequestHandler)

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            self.session.close()


class _IKRequestHandler(BaseHTTPRequestHandler):
    server: IKWebServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self._send_bytes(status, raw, "application/json; charset=utf-8")

    def _read_json_body(self) -> dict[str, Any]:
        length_str = self.headers.get("Content-Length", "0")
        try:
            length = int(length_str)
        except ValueError as err:
            raise ValueError("Invalid Content-Length") from err
        if length < 0:
            raise ValueError("Invalid Content-Length")
        if length == 0:
            return {}
        if length > 10 * 1024 * 1024:
            raise ValueError("Request body too large")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _serve_static(self, rel_path: str) -> None:
        static_root = STATIC_DIR.resolve()
        target = (static_root / rel_path.lstrip("/")).resolve()
        try:
            target.relative_to(static_root)
        except ValueError:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
            return
        if not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        mime = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self._send_bytes(HTTPStatus.OK, target.read_bytes(), mime)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path in ("/", "/index.html"):
                self._serve_static("index.html")
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/") :])
                return
            if path == "/api/robots":
                self._send_json(HTTPStatus.OK, self.server.session.list_robots())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
        except Exception as err:  # pragma: no cover - defensive
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(err)})

    def _validate_post_request_origin(self) -> tuple[HTTPStatus, str] | None:
        """Guard local POST endpoints against cross-origin browser CSRF / DNS rebinding."""
        origin = self.headers.get("Origin")
        host = self.headers.get("Host")
        if origin is not None:
            parsed_origin = urlparse(origin)
            origin_host = parsed_origin.hostname
            bound_host, bound_port = self.server.server_address[:2]
            allowed_hosts = {bound_host, "127.0.0.1", "localhost", "::1"}
            if host:
                allowed_hosts.add(host.split(":")[0].strip("[]"))
            if parsed_origin.scheme not in ("http", "https") or origin_host not in allowed_hosts:
                return HTTPStatus.FORBIDDEN, "cross-origin POST rejected"
            if parsed_origin.port is not None and parsed_origin.port != bound_port:
                return HTTPStatus.FORBIDDEN, "cross-origin port mismatch"

        length_str = self.headers.get("Content-Length", "0")
        try:
            length = int(length_str)
        except ValueError:
            return None
        if length > 0:
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype and ctype != "application/json":
                return HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json"
        return None

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        guard_err = self._validate_post_request_origin()
        if guard_err is not None:
            self._send_json(guard_err[0], {"error": guard_err[1]})
            return
        try:
            body = self._read_json_body()
            if path == "/api/load":
                result = self.server.session.load_robot(
                    robot=body.get("robot"),
                    path=body.get("path"),
                    task_mode=body.get("task_mode"),
                    base_frame=body.get("base_frame"),
                    ee_frames=body.get("ee_frames"),
                    collision_enabled=body.get("collision_enabled"),
                    obstacle=body.get("obstacle"),
                )
                self._send_json(HTTPStatus.OK, result)
                return
            if path == "/api/fk":
                result = self.server.session.compute_fk(
                    q=body.get("q"),
                    reset=bool(body.get("reset", False)),
                    collision_enabled=body.get("collision_enabled"),
                    obstacle=body.get("obstacle"),
                )
                self._send_json(HTTPStatus.OK, result)
                return
            if path == "/api/collision":
                result = self.server.session.set_collision(
                    collision_enabled=body.get("collision_enabled"),
                    obstacle=body.get("obstacle"),
                )
                self._send_json(HTTPStatus.OK, result)
                return
            if path == "/api/solve":
                result = self.server.session.solve(body)
                self._send_json(HTTPStatus.OK, result)
                return
            if path == "/api/plan_motion":
                result = self.server.session.plan_motion(body)
                self._send_json(HTTPStatus.OK, result)
                return
            if path == "/api/random":
                seed_val = body.get("seed")
                seed_int = int(seed_val) if seed_val is not None else None
                result = self.server.session.sample_random(seed=seed_int)
                self._send_json(HTTPStatus.OK, result)
                return
            if path == "/api/trajectory":
                result = self.server.session.plan_trajectory(body)
                self._send_json(HTTPStatus.OK, result)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
        except FileNotFoundError as err:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(err)})
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as err:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
        except Exception as err:  # pragma: no cover - defensive
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(err)})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    robot: str = "cobot_6dof",
    quiet: bool = False,
) -> IKWebServer:
    """Create and return an IKWebServer without blocking."""
    return IKWebServer((host, port), initial_robot=robot, quiet=quiet)


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    robot: str = "cobot_6dof",
    open_browser: bool = True,
    quiet: bool = False,
) -> None:
    """Run the Platform IK WebUI HTTP server until interrupted."""
    server = create_server(host=host, port=port, robot=robot, quiet=quiet)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    print(f"platform_ik webui: {url}", flush=True)

    if open_browser:
        import webbrowser

        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
