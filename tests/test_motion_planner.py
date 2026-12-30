"""Unit and integration tests for NaturalMotionPlanner and collision-aware UniversalIKController."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.multi_robot_bench import get_archetype_specs, write_archetype_urdf
from ik import (
    Box,
    CollisionBody,
    CollisionModel,
    ControlMode,
    GeneralPositionIK,
    MotionPlanResult,
    NaturalIKResult,
    NaturalMotionConfig,
    NaturalMotionPlanner,
    Pose,
    RobotControlSpec,
    Sphere,
    Twist,
    UniversalIKController,
    infer_profile_from_urdf,
)


TIANGONG_URDF = Path(
    r"D:\vr_pose_bridge\app\src\models\walker_tienkung_ei_description\walker_tienkung_ei.urdf"
)


def _assert_c2_min_jerk_bounds(
    tc: unittest.TestCase,
    plan: MotionPlanResult,
    *,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    max_vel: np.ndarray,
    max_acc: np.ndarray,
    max_jerk: np.ndarray,
    tol: float = 1e-5,
) -> None:
    """Strictly verify C2 minimum-jerk boundary conditions and analytical + discrete bounds."""
    tc.assertTrue(plan.success, f"plan failed: {plan.message}")
    tc.assertGreaterEqual(len(plan.points), 2)

    pts = plan.points
    np.testing.assert_allclose(pts[0].q, q_start, atol=1e-5)
    np.testing.assert_allclose(pts[-1].q, q_goal, atol=1e-5)

    # Zero start & end velocity AND acceleration.
    np.testing.assert_allclose(pts[0].qd, 0.0, atol=1e-9)
    np.testing.assert_allclose(pts[-1].qd, 0.0, atol=1e-9)
    np.testing.assert_allclose(pts[0].qdd, 0.0, atol=1e-9)
    np.testing.assert_allclose(pts[-1].qdd, 0.0, atol=1e-9)

    dt = plan.dt
    times = np.array([p.time_s for p in pts], dtype=float)
    np.testing.assert_allclose(np.diff(times), dt, atol=1e-9)

    q_arr = np.asarray([p.q for p in pts], dtype=float)
    qd_arr = np.asarray([p.qd for p in pts], dtype=float)
    qdd_arr = np.asarray([p.qdd for p in pts], dtype=float)

    # Analytical & discrete velocity bounds.
    tc.assertLessEqual(float(np.max(np.abs(qd_arr) / max_vel[None, :])), 1.0 + tol)
    tc.assertLessEqual(float(np.max(np.abs(np.diff(q_arr, axis=0) / dt) / max_vel[None, :])), 1.0 + tol)

    # Analytical & discrete acceleration bounds.
    tc.assertLessEqual(float(np.max(np.abs(qdd_arr) / max_acc[None, :])), 1.0 + tol)
    tc.assertLessEqual(float(np.max(np.abs(np.diff(qd_arr, axis=0) / dt) / max_acc[None, :])), 1.0 + tol)

    # Discrete jerk bounds (C2 continuity).
    tc.assertLessEqual(float(np.max(np.abs(np.diff(qdd_arr, axis=0) / dt) / max_jerk[None, :])), 1.0 + tol)

    # Reported ratios match.
    tc.assertLessEqual(plan.max_vel_ratio, 1.0 + tol)
    tc.assertLessEqual(plan.max_acc_ratio, 1.0 + tol)
    tc.assertLessEqual(plan.max_jerk_ratio, 1.0 + tol)


class TestNaturalMotionPlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="test_motion_planner_")
        cls.tmp_path = Path(cls._tmpdir.name)
        cls.specs = get_archetype_specs()
        cls.profiles = {}
        for name in (
            "humanoid_waist_15dof",
            "dual_arm_fixed_14dof",
            "redundant_7dof",
            "cobot_6dof",
            "mobile_prismatic_8dof",
        ):
            spec = cls.specs[name]
            urdf = write_archetype_urdf(name, cls.tmp_path)
            ee_map = {ee: frame for ee, frame in spec.ee_frames}
            cls.profiles[name] = infer_profile_from_urdf(
                urdf,
                name=name,
                base_frame=spec.base_frame,
                ee_frames=ee_map,
                task_mode=spec.default_task_mode,
                nominal_positions=spec.nominal_positions,
                control_dt=0.02,
            )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _find_cross_body_pair(
        self,
        profile_name: str,
        margin: float = 0.015,
    ) -> tuple[NaturalMotionPlanner, CollisionModel, np.ndarray, np.ndarray]:
        """Construct collision-free start/goal pair whose straight line penetrates torso."""
        prof = self.profiles[profile_name]
        ctrl = prof.create_controller()
        kin = ctrl.kinematics
        cm = prof.build_collision_model(kinematics=kin, min_clearance_m=margin)
        cfg = NaturalMotionConfig(
            collision_margin_m=margin,
            rrt_max_iters=600,
            rrt_step_rad=0.28,
            shortcut_iters=60,
            rng_seed=42,
        )
        planner = NaturalMotionPlanner(ctrl.position_ik, cm, cfg, control_spec=prof.control_spec)

        # Start: left arm swept behind/outward on left side; Goal: left arm across front-right of torso.
        q_start = kin.nominal_q.copy()
        q_goal = kin.nominal_q.copy()

        # Set left arm to reach from back-left (-x, +y) to front-right (+x, -y) so straight line slices torso!
        q_start_map = {
            "left_j1": -1.35,  # swing arm backward/up
            "left_j2": 0.35,   # slightly outward
            "left_j3": 0.0,
            "left_j4": -0.8,
            "left_j5": 0.0,
            "left_j6": 0.0,
            "left_j7": 0.0,
        }
        q_goal_map = {
            "left_j1": 1.25,   # swing arm forward
            "left_j2": -0.35,  # slightly inward across chest
            "left_j3": -0.4,
            "left_j4": -1.1,
            "left_j5": 0.0,
            "left_j6": 0.0,
            "left_j7": 0.0,
        }
        for jn, val in q_start_map.items():
            q_start[kin.joint_q_indices[jn]] = val
        for jn, val in q_goal_map.items():
            q_goal[kin.joint_q_indices[jn]] = val

        # If those exact angles happen not to collide on straight line, adjust shoulder abduction inward.
        if cm.is_path_collision_free([q_start, q_goal], margin=margin):
            q_start[kin.joint_q_indices["left_j1"]] = -1.6
            q_start[kin.joint_q_indices["left_j2"]] = 0.25
            q_start[kin.joint_q_indices["left_j4"]] = -1.2
            q_goal[kin.joint_q_indices["left_j1"]] = 1.4
            q_goal[kin.joint_q_indices["left_j2"]] = -0.55
            q_goal[kin.joint_q_indices["left_j4"]] = -1.3

        # Ensure both endpoints are strictly collision-free while straight line collides with torso.
        if not cm.is_collision_free(q_start, margin=margin):
            q_start[kin.joint_q_indices["left_j2"]] += 0.35
        if not cm.is_collision_free(q_goal, margin=margin):
            q_goal[kin.joint_q_indices["left_j2"]] += 0.35

        # Fallback deterministic search if torso geometry differs slightly: find valid pair slicing torso.
        if (
            not cm.is_collision_free(q_start, margin=margin)
            or not cm.is_collision_free(q_goal, margin=margin)
            or cm.is_path_collision_free([q_start, q_goal], margin=margin)
        ):
            rng = np.random.default_rng(123)
            left_idx = kin.ee_q_indices["left"]
            lo = kin.lower_limits[left_idx]
            hi = kin.upper_limits[left_idx]
            found = False
            for _ in range(300):
                qa = kin.nominal_q.copy()
                qb = kin.nominal_q.copy()
                qa[left_idx] = rng.uniform(lo * 0.8, hi * 0.8)
                qb[left_idx] = rng.uniform(lo * 0.8, hi * 0.8)
                if (
                    cm.is_collision_free(qa, margin=margin)
                    and cm.is_collision_free(qb, margin=margin)
                    and not cm.is_path_collision_free([qa, qb], margin=margin)
                ):
                    q_start, q_goal = qa, qb
                    found = True
                    break
            self.assertTrue(found, f"failed to construct cross-body colliding pair for {profile_name}")

        self.assertTrue(cm.is_collision_free(q_start, margin=margin))
        self.assertTrue(cm.is_collision_free(q_goal, margin=margin))
        self.assertFalse(
            cm.is_path_collision_free([q_start, q_goal], margin=margin),
            f"naive straight line should collide with torso on {profile_name}",
        )
        return planner, cm, q_start, q_goal

    def test_ergonomic_weights_and_natural_ik(self) -> None:
        prof = self.profiles["humanoid_waist_15dof"]
        ctrl = prof.create_controller()
        kin = ctrl.kinematics
        cm = prof.build_collision_model(kinematics=kin, min_clearance_m=0.015)
        planner = NaturalMotionPlanner(ctrl.position_ik, cm, NaturalMotionConfig())

        w = planner.infer_ergonomic_weights()
        idx_waist = kin.joint_q_indices["waist_yaw"]
        idx_shoulder = kin.joint_q_indices["left_j1"]
        idx_wrist = kin.joint_q_indices["left_j7"]
        self.assertGreater(w[idx_waist], w[idx_shoulder])
        self.assertGreater(w[idx_shoulder], w[idx_wrist])

        # Custom override works.
        planner_ov = NaturalMotionPlanner(
            ctrl.position_ik,
            cm,
            NaturalMotionConfig(joint_effort_weights={"left_j7": 5.0}),
        )
        self.assertAlmostEqual(planner_ov.infer_ergonomic_weights()[idx_wrist], 5.0)

        # Solve natural collision-free IK for a reachable front target.
        q_nom = kin.nominal_q.copy()
        fk_nom = kin.forward_kinematics(q_nom)
        target_l = Pose(fk_nom["left"].position + np.array([0.12, -0.05, 0.08]), fk_nom["left"].rotation)
        res = planner.solve_natural_ik({"left": target_l}, q_init=q_nom, check_collision=True)
        self.assertIsInstance(res, NaturalIKResult)
        self.assertTrue(res.success, res.message)
        self.assertFalse(res.in_collision)
        self.assertGreaterEqual(res.min_clearance_m, 0.015)
        self.assertLess(res.max_position_error, 2e-4)  # < 0.2 mm TCP accuracy!
        self.assertLess(res.max_orientation_error, 1e-3)
        self.assertGreaterEqual(res.candidates_evaluated, 1)

    def test_cross_body_humanoid_waist_15dof_detour(self) -> None:
        margin = 0.015
        planner, cm, q_start, q_goal = self._find_cross_body_pair("humanoid_waist_15dof", margin=margin)
        v_lim, a_lim, j_lim = planner._resolve_dynamic_limits()

        # Plan via joint waypoints AND verify determinism.
        plan = planner.plan_motion(q_start, [q_goal], dt=0.02, check_collision=True, margin=margin)
        self.assertTrue(plan.success, plan.message)
        self.assertTrue(plan.detour_used, "cross-body reach must use a detour around torso")
        self.assertFalse(plan.in_collision)
        self.assertGreaterEqual(plan.min_clearance_m, margin - 1e-9)

        # Dense swept collision verification along EVERY trajectory sample.
        dense_rep = cm.check_path([pt.q for pt in plan.points], margin=margin, max_step_rad=0.03)
        self.assertFalse(dense_rep.in_collision)
        self.assertGreaterEqual(dense_rep.min_clearance_m, margin - 1e-9)

        _assert_c2_min_jerk_bounds(
            self, plan, q_start=q_start, q_goal=q_goal, max_vel=v_lim, max_acc=a_lim, max_jerk=j_lim
        )

        # Deterministic repeat with same seed.
        plan2 = planner.plan_motion(q_start, [q_goal], dt=0.02, check_collision=True, margin=margin)
        self.assertEqual(len(plan.points), len(plan2.points))
        np.testing.assert_allclose(plan.points[len(plan.points) // 2].q, plan2.points[len(plan2.points) // 2].q)

        # End-to-end Cartesian target plan_motion on humanoid_waist_15dof.
        target_poses = planner.kinematics.forward_kinematics(q_goal, ee_names=("left", "right"))
        plan_cart = planner.plan_motion(q_start, target_poses, dt=0.02, check_collision=True, margin=margin)
        self.assertTrue(plan_cart.success, plan_cart.message)
        self.assertFalse(plan_cart.in_collision)
        self.assertGreaterEqual(plan_cart.min_clearance_m, margin - 1e-9)
        fk_end = planner.kinematics.forward_kinematics(plan_cart.q_goal, ee_names=("left", "right"))
        self.assertLess(float(np.linalg.norm(fk_end["left"].position - target_poses["left"].position)), 5e-4)

    def test_cross_body_dual_arm_fixed_14dof_detour(self) -> None:
        margin = 0.015
        planner, cm, q_start, q_goal = self._find_cross_body_pair("dual_arm_fixed_14dof", margin=margin)
        v_lim, a_lim, j_lim = planner._resolve_dynamic_limits()

        plan = planner.plan_motion(q_start, [q_goal], dt=0.02, check_collision=True, margin=margin)
        self.assertTrue(plan.success, plan.message)
        self.assertTrue(plan.detour_used)
        self.assertFalse(plan.in_collision)
        self.assertGreaterEqual(plan.min_clearance_m, margin - 1e-9)

        dense_rep = cm.check_path([pt.q for pt in plan.points], margin=margin, max_step_rad=0.03)
        self.assertFalse(dense_rep.in_collision)
        _assert_c2_min_jerk_bounds(
            self, plan, q_start=q_start, q_goal=q_goal, max_vel=v_lim, max_acc=a_lim, max_jerk=j_lim
        )

    def test_fast_straight_line_path_when_clear(self) -> None:
        prof = self.profiles["redundant_7dof"]
        ctrl = prof.create_controller()
        kin = ctrl.kinematics
        cm = prof.build_collision_model(kinematics=kin, min_clearance_m=0.015)
        planner = NaturalMotionPlanner(ctrl.position_ik, cm, NaturalMotionConfig())

        q0 = kin.nominal_q.copy()
        q1 = q0.copy()
        q1[0] += 0.25
        q1[2] -= 0.15

        t0 = time.perf_counter()
        path = planner.plan_collision_free_path(q0, q1, check_collision=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(len(path), 2)
        self.assertLess(elapsed_ms, 50.0)

        plan = planner.plan_motion(q0, [q1], dt=0.02, check_collision=True)
        self.assertTrue(plan.success)
        self.assertFalse(plan.detour_used)
        self.assertFalse(plan.in_collision)

    def test_obstacle_box_avoidance_redundant_7dof(self) -> None:
        prof = self.profiles["redundant_7dof"]
        ctrl = prof.create_controller()
        kin = ctrl.kinematics
        margin = 0.015
        cm = prof.build_collision_model(kinematics=kin, min_clearance_m=margin)

        # Extended arm sweeping cleanly across Y from j1=-0.9 to j1=+0.9 (endpoints > 0.6 m apart).
        q_start = kin.nominal_q.copy()
        q_start[0] = -0.9
        q_start[1] = -0.8
        q_start[3] = -1.2
        q_goal = q_start.copy()
        q_goal[0] = 0.9

        # Place a box obstacle directly at the midpoint EE position along straight sweep!
        q_mid = 0.5 * (q_start + q_goal)
        ee_mid = kin.forward_kinematics(q_mid)["ee"].position
        box_obs = CollisionBody(
            name="blocker_box",
            primitive=Box(center=ee_mid, half_extents=(0.07, 0.07, 0.14)),
            frame_name="world",
            is_obstacle=True,
            category="obstacle",
        )
        cm.add_obstacle(box_obs)

        self.assertTrue(cm.is_collision_free(q_start, margin=margin))
        self.assertTrue(cm.is_collision_free(q_goal, margin=margin))
        self.assertFalse(
            cm.is_path_collision_free([q_start, q_goal], margin=margin),
            "straight line must collide with blocker_box",
        )

        planner = NaturalMotionPlanner(
            ctrl.position_ik,
            cm,
            NaturalMotionConfig(collision_margin_m=margin, rrt_max_iters=600, rng_seed=42),
            control_spec=prof.control_spec,
        )
        v_lim, a_lim, j_lim = planner._resolve_dynamic_limits()
        plan = planner.plan_motion(q_start, [q_goal], dt=0.02, check_collision=True, margin=margin)
        self.assertTrue(plan.success, plan.message)
        self.assertTrue(plan.detour_used)
        self.assertFalse(plan.in_collision)
        self.assertGreaterEqual(plan.min_clearance_m, margin - 1e-9)

        dense_rep = cm.check_path([pt.q for pt in plan.points], margin=margin, max_step_rad=0.03)
        self.assertFalse(dense_rep.in_collision)
        _assert_c2_min_jerk_bounds(
            self, plan, q_start=q_start, q_goal=q_goal, max_vel=v_lim, max_acc=a_lim, max_jerk=j_lim
        )

    def test_obstacle_box_avoidance_cobot_6dof(self) -> None:
        prof = self.profiles["cobot_6dof"]
        ctrl = prof.create_controller()
        kin = ctrl.kinematics
        margin = 0.015
        cm = prof.build_collision_model(kinematics=kin, min_clearance_m=margin)

        q_start = kin.nominal_q.copy()
        q_start[0] = -0.8
        q_start[1] = -0.9
        q_start[2] = 1.2
        q_goal = q_start.copy()
        q_goal[0] = 0.8

        q_mid = 0.5 * (q_start + q_goal)
        ee_mid = kin.forward_kinematics(q_mid)["ee"].position
        cm.add_obstacle(
            CollisionBody(
                name="cobot_pillar",
                primitive=Box(center=ee_mid, half_extents=(0.07, 0.07, 0.14)),
                frame_name="world",
                is_obstacle=True,
                category="obstacle",
            )
        )
        self.assertTrue(cm.is_collision_free(q_start, margin=margin))
        self.assertTrue(cm.is_collision_free(q_goal, margin=margin))
        self.assertFalse(cm.is_path_collision_free([q_start, q_goal], margin=margin))

        planner = NaturalMotionPlanner(
            ctrl.position_ik,
            cm,
            NaturalMotionConfig(collision_margin_m=margin, rrt_max_iters=600, rng_seed=42),
            control_spec=prof.control_spec,
        )
        v_lim, a_lim, j_lim = planner._resolve_dynamic_limits()
        plan = planner.plan_motion(q_start, [q_goal], dt=0.02, check_collision=True, margin=margin)
        self.assertTrue(plan.success, plan.message)
        self.assertTrue(plan.detour_used)
        self.assertFalse(plan.in_collision)
        self.assertGreaterEqual(plan.min_clearance_m, margin - 1e-9)
        _assert_c2_min_jerk_bounds(
            self, plan, q_start=q_start, q_goal=q_goal, max_vel=v_lim, max_acc=a_lim, max_jerk=j_lim
        )

    def test_universal_controller_all_modes_with_collision(self) -> None:
        prof = self.profiles["redundant_7dof"]
        margin = 0.015
        ctrl_plain = prof.create_controller()
        kin = ctrl_plain.kinematics
        cm = prof.build_collision_model(kinematics=kin, min_clearance_m=margin)
        ctrl = prof.create_controller(
            kinematics=kin,
            collision_model=cm,
            motion_config=NaturalMotionConfig(collision_margin_m=margin, rrt_max_iters=500, rng_seed=42),
        )

        # Start configuration (extended cleanly forward so q_start and q_goal are well separated).
        q_start = kin.nominal_q.copy()
        q_start[0] = -0.85
        q_start[1] = -0.8
        q_start[3] = -1.2
        ctrl.reset(q_start)

        # 1. Position mode (collision-free nearby target succeeds).
        pose_start = kin.forward_kinematics(q_start)["ee"]
        pose_near = Pose(pose_start.position + np.array([0.0, 0.03, 0.02]), pose_start.rotation)
        cmd_pos = ctrl.step_position({"ee": pose_near}, dt=0.02)
        self.assertTrue(cmd_pos.success, cmd_pos.message)
        self.assertEqual(cmd_pos.mode, ControlMode.POSITION)
        self.assertTrue(cm.is_collision_free(cmd_pos.q, margin=margin))

        # 2. Delta-position mode (target & twist variants).
        cmd_dp = ctrl.step_delta_position(targets={"ee": pose_near}, dt=0.02)
        self.assertTrue(cmd_dp.success, cmd_dp.message)
        self.assertEqual(cmd_dp.mode, ControlMode.DELTA_POSITION)
        self.assertTrue(cm.is_collision_free(cmd_dp.q, margin=margin))

        cmd_dp_tw = ctrl.step_delta_position(
            twists={"ee": Twist(linear_m_s=(0.0, 0.05, 0.0), frame="base")},
            dt=0.02,
        )
        self.assertTrue(cmd_dp_tw.success, cmd_dp_tw.message)
        self.assertTrue(cm.is_collision_free(cmd_dp_tw.q, margin=margin))

        # 3. Position mode step guard rejects a step that would penetrate an obstacle placed right ahead.
        ctrl.reset(q_start)
        q_goal = q_start.copy()
        q_goal[0] = 0.85
        q_mid = 0.5 * (q_start + q_goal)
        ee_mid = kin.forward_kinematics(q_mid)["ee"].position
        cm.add_obstacle(
            CollisionBody(
                name="mid_wall",
                primitive=Box(center=ee_mid, half_extents=(0.07, 0.07, 0.14)),
                frame_name="world",
                is_obstacle=True,
                category="obstacle",
            )
        )
        self.assertTrue(cm.is_collision_free(q_start, margin=margin))
        self.assertTrue(cm.is_collision_free(q_goal, margin=margin))
        self.assertFalse(cm.is_path_collision_free([q_start, q_goal], margin=margin))

        # With large velocity/acc limits so a single step tries to jump straight across mid_wall:
        fast_spec = RobotControlSpec(
            control_dt=0.5,
            default_max_velocity_rad_s=10.0,
            default_max_acceleration_rad_s2=100.0,
        )
        ctrl_fast = UniversalIKController(
            prof.robot_config,
            position_config=prof.position_config,
            velocity_config=prof.velocity_config,
            control_spec=fast_spec,
            kinematics=kin,
            collision_model=cm,
            motion_config=NaturalMotionConfig(collision_margin_m=margin),
        )
        ctrl_fast.reset(q_start)
        pose_goal = kin.forward_kinematics(q_goal)["ee"]
        cmd_blocked = ctrl_fast.step_position({"ee": pose_goal}, dt=0.5)
        self.assertFalse(cmd_blocked.success, "penetrating direct jump should be blocked")
        self.assertIn("collision_avoidance", cmd_blocked.clamp_reasons)
        self.assertTrue(cm.is_collision_free(cmd_blocked.q, margin=margin))

        # 4. Trajectory mode automatically routes AROUND mid_wall with 0 collisions!
        ctrl.reset(q_start)
        cmd_traj = ctrl.plan_trajectory([{"ee": pose_goal}], q_start=q_start, dt=0.02)
        self.assertTrue(cmd_traj.success, cmd_traj.message)
        self.assertEqual(cmd_traj.mode, ControlMode.TRAJECTORY)
        self.assertGreater(len(cmd_traj.trajectory), 5)
        traj_rep = cm.check_path([p.q for p in cmd_traj.trajectory], margin=margin, max_step_rad=0.03)
        self.assertFalse(traj_rep.in_collision)
        self.assertGreaterEqual(traj_rep.min_clearance_m, margin - 1e-9)

        # 5. Velocity mode: hard-stop prevents driving EE directly into a nearby sphere obstacle!
        cm.clear_obstacles()
        ctrl.reset(q_start)
        ee_p = kin.forward_kinematics(q_start)["ee"].position
        # Place sphere directly in +Y direction right at margin + 4mm from EE capsule (~radius 0.042).
        obs_r = 0.06
        sphere_center = ee_p + np.array([0.0, 0.042 + obs_r + margin + 0.004, 0.0])
        cm.add_obstacle(
            CollisionBody(
                name="near_sphere",
                primitive=Sphere(center=sphere_center, radius=obs_r),
                frame_name="world",
                is_obstacle=True,
                category="obstacle",
            )
        )
        if not cm.is_collision_free(q_start, margin=margin):
            cm.clear_obstacles()
            sphere_center = ee_p + np.array([0.0, 0.14, 0.0])
            cm.add_obstacle(
                CollisionBody(
                    name="near_sphere",
                    primitive=Sphere(center=sphere_center, radius=obs_r),
                    frame_name="world",
                    is_obstacle=True,
                    category="obstacle",
                )
            )
        self.assertTrue(cm.is_collision_free(q_start, margin=margin))

        # Drive straight toward the sphere in +Y for 25 ticks; hard-stop must prevent penetration!
        any_collision_clamp = False
        for _ in range(25):
            cmd_v = ctrl.step_velocity(
                twists={"ee": Twist(linear_m_s=(0.0, 0.25, 0.0), frame="base")},
                dt=0.02,
            )
            self.assertTrue(cmd_v.success, cmd_v.message)
            if "collision_avoidance" in cmd_v.clamp_reasons:
                any_collision_clamp = True
            self.assertTrue(
                cm.is_collision_free(cmd_v.q, margin=margin - 1e-4),
                f"velocity hard-stop allowed penetration: clearance={cm.min_clearance(cmd_v.q):.4f}m",
            )
        self.assertTrue(any_collision_clamp, "expected collision_avoidance guard to engage near obstacle")

        # 6. Velocity mode nullspace repulsion pushes elbow away while holding TCP pose!
        cm.clear_obstacles()
        ctrl.reset(q_start)
        # Place a small sphere near link3/elbow (within clearance_influence_m=0.08) without hitting EE.
        wire = cm.wireframe_geometry(q_start)
        mid_caps = [c for c in wire["capsules"] if c["category"] == "link"]
        if len(mid_caps) >= 3:
            c_elbow = mid_caps[len(mid_caps) // 2]
            elbow_pt = 0.5 * (np.asarray(c_elbow["p0"]) + np.asarray(c_elbow["p1"]))
            obs_pos = elbow_pt + np.array([0.0, 0.0, -0.105])
            cm.add_obstacle(
                CollisionBody(
                    name="elbow_nudge",
                    primitive=Sphere(center=obs_pos, radius=0.035),
                    frame_name="world",
                    is_obstacle=True,
                    category="obstacle",
                )
            )
            if cm.is_collision_free(q_start, margin=margin):
                d0 = cm.min_clearance(q_start)
                cmd_rep = ctrl.step_velocity(
                    twists={"ee": Twist(linear_m_s=(0.0, 0.0, 0.01), frame="base")},
                    dt=0.02,
                )
                self.assertTrue(cmd_rep.success)
                self.assertGreaterEqual(cm.min_clearance(cmd_rep.q), d0 - 1e-3)

    def test_parameterize_minimum_jerk_multi_waypoint_strict_bounds(self) -> None:
        prof = self.profiles["cobot_6dof"]
        ctrl = prof.create_controller()
        kin = ctrl.kinematics
        planner = NaturalMotionPlanner(ctrl.position_ik, None, NaturalMotionConfig())

        q0 = kin.nominal_q.copy()
        q1 = q0 + np.array([0.5, -0.3, 0.4, -0.2, 0.3, -0.4])
        q2 = q0 + np.array([1.0, 0.2, -0.3, 0.4, -0.2, 0.5])
        q3 = q0 + np.array([0.4, 0.4, 0.2, -0.5, 0.4, 0.1])

        max_v = np.full(kin.nq, 1.2)
        max_a = np.full(kin.nq, 4.5)
        max_j = np.full(kin.nq, 20.0)
        dt = 0.02

        pts = planner.parameterize_minimum_jerk(
            [q0, q1, q2, q3],
            dt=dt,
            max_vel=max_v,
            max_acc=max_a,
            max_jerk=max_j,
        )
        self.assertGreater(len(pts), 10)
        np.testing.assert_allclose(pts[0].q, q0, atol=1e-6)
        np.testing.assert_allclose(pts[-1].q, q3, atol=1e-6)
        np.testing.assert_allclose(pts[0].qd, 0.0, atol=1e-9)
        np.testing.assert_allclose(pts[-1].qd, 0.0, atol=1e-9)
        np.testing.assert_allclose(pts[0].qdd, 0.0, atol=1e-9)
        np.testing.assert_allclose(pts[-1].qdd, 0.0, atol=1e-9)

        q_arr = np.asarray([p.q for p in pts], dtype=float)
        qd_arr = np.asarray([p.qd for p in pts], dtype=float)
        qdd_arr = np.asarray([p.qdd for p in pts], dtype=float)

        self.assertLessEqual(float(np.max(np.abs(qd_arr) / max_v[None, :])), 1.0 + 1e-5)
        self.assertLessEqual(float(np.max(np.abs(np.diff(q_arr, axis=0) / dt) / max_v[None, :])), 1.0 + 1e-5)
        self.assertLessEqual(float(np.max(np.abs(qdd_arr) / max_a[None, :])), 1.0 + 1e-5)
        self.assertLessEqual(float(np.max(np.abs(np.diff(qd_arr, axis=0) / dt) / max_a[None, :])), 1.0 + 1e-5)
        self.assertLessEqual(float(np.max(np.abs(np.diff(qdd_arr, axis=0) / dt) / max_j[None, :])), 1.0 + 1e-5)

    def test_multi_waypoint_cartesian_plan_and_config_validation(self) -> None:
        # Config validation rejects bad inputs.
        with self.assertRaises(ValueError):
            NaturalMotionConfig(collision_margin_m=-0.01)
        with self.assertRaises(ValueError):
            NaturalMotionConfig(rrt_max_iters=0)
        with self.assertRaises(ValueError):
            NaturalMotionConfig(rrt_goal_bias=1.5)

        prof = self.profiles["redundant_7dof"]
        ctrl = prof.create_controller()
        kin = ctrl.kinematics
        margin = 0.015
        cm = prof.build_collision_model(kinematics=kin, min_clearance_m=margin)
        planner = NaturalMotionPlanner(
            ctrl.position_ik,
            cm,
            NaturalMotionConfig(collision_margin_m=margin, rng_seed=42),
            control_spec=prof.control_spec,
        )

        q0 = kin.nominal_q.copy()
        q1 = q0.copy()
        q1[0] += 0.4
        q1[3] += 0.3
        q2 = q0.copy()
        q2[0] -= 0.4
        q2[2] += 0.25
        wp1 = kin.forward_kinematics(q1)
        wp2 = kin.forward_kinematics(q2)

        v_lim, a_lim, j_lim = planner._resolve_dynamic_limits()
        plan = planner.plan_motion(q0, [wp1, wp2], dt=0.02, check_collision=True, margin=margin)
        self.assertTrue(plan.success, plan.message)
        self.assertFalse(plan.in_collision)
        self.assertEqual(len(plan.ik_results), 2)
        self.assertGreaterEqual(plan.min_clearance_m, margin - 1e-9)
        fk_final = kin.forward_kinematics(plan.q_goal)
        self.assertLess(float(np.linalg.norm(fk_final["ee"].position - wp2["ee"].position)), 5e-4)
        _assert_c2_min_jerk_bounds(
            self, plan, q_start=q0, q_goal=plan.q_goal, max_vel=v_lim, max_acc=a_lim, max_jerk=j_lim
        )

        # Unified UniversalIKController.step() dispatch works across all 4 modes with collision_model.
        ctrl_col = prof.create_controller(kinematics=kin, collision_model=cm)
        ctrl_col.reset(q0)
        c1 = ctrl_col.step(mode="position", targets=wp1, dt=0.02)
        self.assertTrue(c1.success)
        c2 = ctrl_col.step(mode="delta_position", targets=wp1, dt=0.02)
        self.assertTrue(c2.success)
        c3 = ctrl_col.step(mode="velocity", targets=wp1, dt=0.02)
        self.assertTrue(c3.success)
        c4 = ctrl_col.step(mode="trajectory", waypoints=[wp1, wp2], dt=0.02)
        self.assertTrue(c4.success)
        self.assertFalse(cm.check_path([p.q for p in c4.trajectory], margin=margin).in_collision)

        # Backward compatibility: collision_model=None works identically.
        ctrl_nocol = prof.create_controller(kinematics=kin, collision_model=None)
        ctrl_nocol.reset(q0)
        c_nc = ctrl_nocol.step(mode="trajectory", waypoints=[wp1, wp2], dt=0.02)
        self.assertTrue(c_nc.success)
        self.assertGreater(len(c_nc.trajectory), 5)

    def test_step_velocity_failure_path_with_collision_model(self) -> None:
        """Ensure step_velocity handles failed velocity IK cleanly when collision_model is active."""
        from unittest.mock import patch
        from ik.types import VelocityResult

        prof = self.profiles["redundant_7dof"]
        margin = 0.015
        ctrl_plain = prof.create_controller()
        kin = ctrl_plain.kinematics
        cm = prof.build_collision_model(kinematics=kin, min_clearance_m=margin)
        ctrl = prof.create_controller(kinematics=kin, collision_model=cm)
        q0 = kin.nominal_q.copy()
        ctrl.reset(q0)

        failed_vel = VelocityResult(
            success=False,
            joint_velocities_rad_s={jn: 0.0 for jn in kin.active_joint_names},
            scale=0.0,
            message="mock infeasible velocity",
        )
        with patch.object(ctrl.velocity_ik, "solve", return_value=failed_vel):
            cmd_fail = ctrl.step_velocity(
                twists={"ee": Twist(linear_m_s=(0.1, 0.0, 0.0), frame="base")},
                dt=0.02,
            )
        self.assertFalse(cmd_fail.success)
        self.assertEqual(cmd_fail.mode, ControlMode.VELOCITY)
        self.assertIn("velocity IK failed", cmd_fail.message)
        self.assertNotIn("collision_avoidance", cmd_fail.clamp_reasons)

        # Also test failure path when starting inside a collision: tags collision_avoidance cleanly.
        ee_p = kin.forward_kinematics(q0)["ee"].position
        cm.add_obstacle(
            CollisionBody(
                name="overlap_sphere",
                primitive=Sphere(center=ee_p, radius=0.08),
                frame_name="world",
                is_obstacle=True,
                category="obstacle",
            )
        )
        with patch.object(ctrl.velocity_ik, "solve", return_value=failed_vel):
            cmd_fail_col = ctrl.step_velocity(
                twists={"ee": Twist(linear_m_s=(0.1, 0.0, 0.0), frame="base")},
                dt=0.02,
            )
        self.assertFalse(cmd_fail_col.success)
        self.assertIn("collision_avoidance", cmd_fail_col.clamp_reasons)

    @unittest.skipUnless(TIANGONG_URDF.is_file(), "Tiangong 2 Pro URDF not available on this host")
    def test_real_tiangong_cross_body_detour(self) -> None:
        margin = 0.015
        prof = infer_profile_from_urdf(
            TIANGONG_URDF,
            base_frame="pelvis",
            ee_frames={"left": "wrist_roll_l_link", "right": "wrist_roll_r_link"},
            control_dt=0.02,
        )
        ctrl = prof.create_controller()
        kin = ctrl.kinematics
        cm = prof.build_collision_model(kinematics=kin, min_clearance_m=margin)
        planner = NaturalMotionPlanner(
            ctrl.position_ik,
            cm,
            NaturalMotionConfig(collision_margin_m=margin, rrt_max_iters=700, rng_seed=42),
            control_spec=prof.control_spec,
        )

        # Sample a real collision-free start/goal pair for left arm whose straight line hits torso.
        rng = np.random.default_rng(7)
        left_idx = kin.ee_q_indices["left"]
        lo = kin.lower_limits[left_idx]
        hi = kin.upper_limits[left_idx]
        q_start = None
        q_goal = None
        for _ in range(400):
            qa = kin.nominal_q.copy()
            qb = kin.nominal_q.copy()
            qa[left_idx] = rng.uniform(lo * 0.75, hi * 0.75)
            qb[left_idx] = rng.uniform(lo * 0.75, hi * 0.75)
            if (
                cm.is_collision_free(qa, margin=margin)
                and cm.is_collision_free(qb, margin=margin)
                and not cm.is_path_collision_free([qa, qb], margin=margin)
            ):
                q_start, q_goal = qa, qb
                break
        self.assertIsNotNone(q_start, "failed to find colliding straight-line pair on Tiangong URDF")
        assert q_start is not None and q_goal is not None

        v_lim, a_lim, j_lim = planner._resolve_dynamic_limits()
        plan = planner.plan_motion(q_start, [q_goal], dt=0.02, check_collision=True, margin=margin)
        self.assertTrue(plan.success, plan.message)
        self.assertTrue(plan.detour_used)
        self.assertFalse(plan.in_collision)
        self.assertGreaterEqual(plan.min_clearance_m, margin - 1e-9)
        dense_rep = cm.check_path([pt.q for pt in plan.points], margin=margin, max_step_rad=0.03)
        self.assertFalse(dense_rep.in_collision)
        _assert_c2_min_jerk_bounds(
            self, plan, q_start=q_start, q_goal=q_goal, max_vel=v_lim, max_acc=a_lim, max_jerk=j_lim
        )


if __name__ == "__main__":
    unittest.main()
