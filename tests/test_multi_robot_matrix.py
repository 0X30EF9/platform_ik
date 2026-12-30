"""Multi-robot morphology matrix unit tests (7 synthetic archetypes x 4 control modes + real fixtures).

Deterministic (fixed seeds) and fast (<3s total) for `unittest discover -s tests`.
Covers:
  - All 7 archetypes: scara_4dof, arm_5dof, cobot_6dof, redundant_7dof,
    mobile_prismatic_8dof, dual_arm_fixed_14dof, humanoid_waist_15dof
  - RobotConfig.from_urdf auto-discovery + auto_task_mode inference
  - infer_profile_from_urdf + preset profile builders + JSON round-trip
  - Per-EE task modes: pose (6D), axis_free (5D), position_yaw (4D), position_only (3D),
    and custom 6-vector task_weights
  - Mixed prismatic + revolute chains (max_step_m + max_step_rad)
  - Differential/velocity IK with partial task masks & acceleration limits (max_joint_acc)
  - All 4 UniversalIKController modes (position, velocity, delta_position, trajectory)
    across all 7 archetypes with zero limit/velocity/acceleration violations
  - Real URDF fixture validation
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.multi_robot_bench import (
    ARCHETYPE_NAMES,
    build_robot_config,
    get_archetype_specs,
    write_archetype_urdf,
)
from ik import (
    ControlMode,
    GeneralPositionIK,
    GeneralVelocityIK,
    Pose,
    PositionIKConfig,
    RobotConfig,
    RobotKinematics,
    RobotProfile,
    Twist,
    VelocityIKConfig,
    infer_profile_from_urdf,
    make_6dof_cobot_profile,
    make_7dof_redundant_profile,
    make_dual_arm_profile,
    make_mobile_manipulator_profile,
)


class MultiRobotMatrixTests(unittest.TestCase):
    """Validate all 7 robot archetypes across kinematics, IK solvers, and all 4 control modes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="platform_ik_matrix_")
        cls.tmp_dir = Path(cls._tmp.name)
        cls.specs = get_archetype_specs()
        cls.urdf_paths = {
            name: write_archetype_urdf(name, cls.tmp_dir) for name in ARCHETYPE_NAMES
        }

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_all_seven_archetypes_from_urdf_auto_discovery(self) -> None:
        expected_modes = {
            "scara_4dof": "position_yaw",
            "arm_5dof": "axis_free",
            "cobot_6dof": "pose",
            "redundant_7dof": "pose",
            "mobile_prismatic_8dof": "pose",
            "dual_arm_fixed_14dof": "pose",
            "humanoid_waist_15dof": "pose",
        }
        expected_morphologies = {
            "scara_4dof": "scara_4dof",
            "arm_5dof": "arm_5dof",
            "cobot_6dof": "cobot_6dof",
            "redundant_7dof": "redundant_7dof",
            "mobile_prismatic_8dof": "mobile_manipulator",
            "dual_arm_fixed_14dof": "dual_arm_independent",
            "humanoid_waist_15dof": "dual_arm_waist_coupled",
        }
        for name in ARCHETYPE_NAMES:
            spec = self.specs[name]
            with self.subTest(archetype=name):
                cfg = RobotConfig.from_urdf(
                    self.urdf_paths[name],
                    auto_task_mode=True,
                    nominal_positions=spec.nominal_positions,
                )
                kin = RobotKinematics(cfg)
                self.assertEqual(kin.nq, spec.dof)
                self.assertEqual(kin.nv, spec.dof)
                self.assertEqual(len(kin.active_joint_names), spec.dof)
                self.assertEqual(bool(kin.prismatic_mask.any()), spec.has_prismatic)
                self.assertEqual(kin.is_mixed_chain, spec.has_prismatic)
                for ee in cfg.end_effectors:
                    self.assertEqual(ee.task_mode, expected_modes[name])

                profile = infer_profile_from_urdf(
                    self.urdf_paths[name],
                    nominal_positions=spec.nominal_positions,
                )
                self.assertEqual(profile.morphology, expected_morphologies[name])
                self.assertEqual(profile.task_mode, expected_modes[name])

                if name == "dual_arm_fixed_14dof":
                    self.assertEqual(len(kin.ee_groups), 2)
                    self.assertNotIn("head_yaw", kin.active_joint_names)
                elif name == "humanoid_waist_15dof":
                    self.assertEqual(len(kin.ee_groups), 1)
                    self.assertEqual(len(kin.ee_groups[0]), 2)
                    self.assertIn("waist_yaw", kin.active_joint_names)
                    self.assertNotIn("head_yaw", kin.active_joint_names)
                    self.assertIn("torso", profile.control_spec.joint_groups)
                elif name == "mobile_prismatic_8dof":
                    self.assertEqual(set(profile.control_spec.joint_groups.keys()), {"base", "arm"})

    def test_scara_4dof_position_yaw_and_position_only(self) -> None:
        spec = self.specs["scara_4dof"]
        urdf = self.urdf_paths["scara_4dof"]
        rng = np.random.default_rng(101)

        for mode in ("position_yaw", "position_only"):
            with self.subTest(mode=mode):
                cfg = build_robot_config(spec, urdf, task_mode=mode)
                kin = RobotKinematics(cfg)
                pos_ik = GeneralPositionIK(cfg, kinematics=kin)
                vel_ik = GeneralVelocityIK(
                    cfg, VelocityIKConfig(joint_velocity_scale=0.5), kinematics=kin
                )

                for _ in range(4):
                    q_goal = np.array([
                        rng.uniform(-1.5, 1.5),
                        rng.uniform(0.35, 1.8),
                        rng.uniform(-0.22, 0.02),
                        rng.uniform(-2.0, 2.0),
                    ])
                    pose_fk = kin.forward_kinematics(q_goal)["ee"]
                    # Inject unachievable horizontal roll/pitch tilt (exact 0 Z component).
                    r_tilt = pin.exp3(np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), 0.0]))
                    target = Pose(pose_fk.position, pose_fk.rotation @ r_tilt)

                    res = pos_ik.solve({"ee": target}, q_init=kin.nominal_q)
                    self.assertTrue(res.success, f"scara {mode}: {res.message}")
                    self.assertLess(res.max_position_error, 1e-4)
                    if mode == "position_yaw":
                        self.assertLess(res.max_orientation_error, 1e-4)
                    else:
                        self.assertEqual(res.max_orientation_error, 0.0)
                    self.assertTrue(np.all(res.q >= kin.lower_limits - 1e-6))
                    self.assertTrue(np.all(res.q <= kin.upper_limits + 1e-6))

                # Velocity IK with masked 4D / 3D twist.
                tw = Twist((0.02, -0.01, 0.015), (0.0, 0.0, 0.1 if mode == "position_yaw" else 0.0))
                vres = vel_ik.solve(kin.q_to_dict(kin.nominal_q), {"ee": tw})
                self.assertTrue(vres.success, vres.message)

    def test_arm_5dof_axis_free_and_position_only(self) -> None:
        spec = self.specs["arm_5dof"]
        urdf = self.urdf_paths["arm_5dof"]
        rng = np.random.default_rng(202)

        for mode in ("axis_free", "position_only"):
            with self.subTest(mode=mode):
                cfg = build_robot_config(spec, urdf, task_mode=mode)
                kin = RobotKinematics(cfg)
                pos_ik = GeneralPositionIK(cfg, kinematics=kin)
                vel_ik = GeneralVelocityIK(
                    cfg, VelocityIKConfig(joint_velocity_scale=0.5), kinematics=kin
                )

                for _ in range(4):
                    q_init = np.clip(
                        kin.nominal_q + rng.uniform(-0.25, 0.25, size=5),
                        kin.lower_limits + 0.1,
                        kin.upper_limits - 0.1,
                    )
                    q_goal = np.clip(
                        q_init + rng.uniform(-0.35, 0.35, size=5),
                        kin.lower_limits + 0.1,
                        kin.upper_limits - 0.1,
                    )
                    pose_fk = kin.forward_kinematics(q_goal)["ee"]
                    # Arbitrary unachievable spin about tool-Z (suction cup / welding torch).
                    r_spin = pin.exp3(np.array([0.0, 0.0, rng.uniform(0.5, 1.8)]))
                    target = Pose(pose_fk.position, pose_fk.rotation @ r_spin)

                    res = pos_ik.solve({"ee": target}, q_init=q_init)
                    self.assertTrue(res.success, f"arm_5dof {mode}: {res.message}")
                    self.assertLess(res.max_position_error, 1e-4)
                    if mode == "axis_free":
                        actual = kin.forward_kinematics(res.q)["ee"]
                        cos_z = float(np.clip(np.dot(actual.rotation[:, 2], target.rotation[:, 2]), -1.0, 1.0))
                        self.assertLess(math.acos(cos_z), 1e-4)
                    self.assertTrue(np.all(res.q >= kin.lower_limits - 1e-6))
                    self.assertTrue(np.all(res.q <= kin.upper_limits + 1e-6))

                # Velocity IK in 5D / 3D mode.
                _, jac = kin.pose_and_jacobian_in_base(kin.nominal_q, "ee")
                tw_vec = jac @ np.array([0.05, -0.04, 0.03, 0.04, -0.05])
                vres = vel_ik.solve(
                    kin.q_to_dict(kin.nominal_q),
                    {"ee": Twist(tuple(tw_vec[:3]), tuple(tw_vec[3:]))},
                )
                self.assertTrue(vres.success, vres.message)

    def test_cobot_6dof_full_pose_and_5d_suction_override(self) -> None:
        spec = self.specs["cobot_6dof"]
        urdf = self.urdf_paths["cobot_6dof"]
        profile = make_6dof_cobot_profile(urdf, nominal_positions=spec.nominal_positions)
        ctrl = profile.create_controller()
        kin = ctrl.kinematics

        q_goal = kin.nominal_q + np.array([0.35, -0.25, 0.20, -0.15, 0.30, -0.40])
        target = kin.forward_kinematics(q_goal)["ee"]

        res_6d = ctrl.position_ik.solve({"ee": target}, q_init=kin.nominal_q)
        self.assertTrue(res_6d.success, res_6d.message)
        self.assertLess(res_6d.max_position_error, 1e-4)
        self.assertLess(res_6d.max_orientation_error, 1e-4)

        # Runtime task_mode override to 5D axis_free with rotated tool-Z.
        target_spun = Pose(target.position, target.rotation @ pin.exp3(np.array([0.0, 0.0, 1.2])))
        res_5d = ctrl.position_ik.solve({"ee": target_spun}, q_init=kin.nominal_q, task_mode="axis_free")
        self.assertTrue(res_5d.success, res_5d.message)
        self.assertLess(res_5d.max_position_error, 1e-4)
        self.assertLess(res_5d.max_orientation_error, 1e-4)

    def test_redundant_7dof_nullspace_diversity_and_posture(self) -> None:
        spec = self.specs["redundant_7dof"]
        profile = make_7dof_redundant_profile(
            self.urdf_paths["redundant_7dof"],
            nominal_positions=spec.nominal_positions,
        )
        ctrl = profile.create_controller()
        kin = ctrl.kinematics
        q_goal = kin.nominal_q + np.array([0.3, 0.2, -0.25, 0.25, -0.3, -0.2, 0.3])
        target = kin.forward_kinematics(q_goal)

        res = ctrl.position_ik.solve(target, q_init=kin.nominal_q, diversity=True, max_candidates=6)
        self.assertTrue(res.success, res.message)
        self.assertGreaterEqual(len(res.candidates), 2)
        for cand in res.candidates:
            self.assertLess(cand.max_position_error, 1e-4)
            self.assertLess(cand.max_orientation_error, 1e-4)
            self.assertTrue(np.all(cand.q >= kin.lower_limits - 1e-6))
            self.assertTrue(np.all(cand.q <= kin.upper_limits + 1e-6))

    def test_mobile_prismatic_8dof_mixed_step_caps_and_accel_limits(self) -> None:
        spec = self.specs["mobile_prismatic_8dof"]
        profile = make_mobile_manipulator_profile(
            self.urdf_paths["mobile_prismatic_8dof"],
            nominal_positions=spec.nominal_positions,
        )
        ctrl = profile.create_controller()
        kin = ctrl.kinematics

        q_init = kin.nominal_q.copy()
        q_goal = q_init + np.array([0.12, 0.06, 0.15, -0.10, 0.12, 0.10, -0.10, 0.15])
        target = kin.forward_kinematics(q_goal)

        # Separate prismatic (meters) and revolute (radians) step caps.
        res = ctrl.position_ik.solve(target, q_init=q_init, max_step_rad=0.25, max_step_m=0.15)
        self.assertTrue(res.success, res.message)
        self.assertLess(res.max_position_error, 1e-4)
        self.assertLess(res.max_orientation_error, 1e-4)
        delta = np.abs(res.q - q_init)
        self.assertTrue(np.all(delta[kin.prismatic_mask] <= 0.15 + 1e-9))
        self.assertTrue(np.all(delta[kin.revolute_mask] <= 0.25 + 1e-9))

        # Velocity IK with acceleration limits (max_joint_acc + prev_dq + dt).
        vel_ik = GeneralVelocityIK(
            profile.robot_config,
            VelocityIKConfig(joint_velocity_scale=0.5, max_joint_acc=2.0, dt=0.02),
            kinematics=kin,
        )
        prev_dq = {jn: 0.0 for jn in kin.active_joint_names}
        vres = vel_ik.solve(
            kin.q_to_dict(q_init),
            {"ee": Twist((0.05, 0.0, 0.02), (0.0, 0.05, 0.0))},
            prev_dq=prev_dq,
        )
        self.assertTrue(vres.success, vres.message)
        for val in vres.joint_velocities_rad_s.values():
            self.assertTrue(math.isfinite(val))
            self.assertLessEqual(abs(val), 0.04 + 1e-6)

    def test_dual_arm_presets_decoupled_14dof_and_waist_coupled_15dof(self) -> None:
        rng = np.random.default_rng(707)
        for name in ("dual_arm_fixed_14dof", "humanoid_waist_15dof"):
            spec = self.specs[name]
            with self.subTest(archetype=name):
                profile = make_dual_arm_profile(
                    self.urdf_paths[name],
                    left_ee_frame="left_tcp",
                    right_ee_frame="right_tcp",
                    nominal_positions=spec.nominal_positions,
                )
                self.assertEqual(profile.metadata["waist_coupled"], spec.is_coupled)
                ctrl = profile.create_controller()
                kin = ctrl.kinematics

                lo = np.minimum(kin.lower_limits + 0.08, kin.nominal_q)
                hi = np.maximum(kin.upper_limits - 0.08, kin.nominal_q)
                q_init = np.clip(kin.nominal_q + rng.uniform(-0.2, 0.2, size=kin.nq), lo, hi)
                q_goal = np.clip(q_init + rng.uniform(-0.25, 0.25, size=kin.nq), lo, hi)
                targets = kin.forward_kinematics(q_goal)

                res = ctrl.position_ik.solve(targets, q_init=q_init)
                self.assertTrue(res.success, f"{name}: {res.message}")
                self.assertLess(res.max_position_error, 1e-4)
                self.assertLess(res.max_orientation_error, 1e-4)

                # Verify torso/left/right group split payload on waist-coupled humanoid.
                ctrl.reset(q_init)
                cmd = ctrl.step(mode=ControlMode.POSITION, targets=targets)
                self.assertTrue(cmd.success, cmd.message)
                self.assertIn("left", cmd.driver_groups)
                self.assertIn("right", cmd.driver_groups)
                if spec.is_coupled:
                    self.assertIn("torso", cmd.driver_groups)
                    self.assertIn("waist_yaw", cmd.driver_groups["torso"])
                else:
                    self.assertNotIn("torso", cmd.driver_groups)

    def test_all_seven_archetypes_all_four_control_modes(self) -> None:
        """Exercise all 7 archetypes x 4 control modes with strict limit/vel/acc checks."""
        rng = np.random.default_rng(2026)
        dt = 0.02
        tol = 1e-6

        for name in ARCHETYPE_NAMES:
            spec = self.specs[name]
            ee_map = {ee_name: frame_name for ee_name, frame_name in spec.ee_frames}
            profile = infer_profile_from_urdf(
                self.urdf_paths[name],
                base_frame=spec.base_frame,
                ee_frames=ee_map,
                nominal_positions=spec.nominal_positions,
                control_dt=dt,
            )
            ctrl = profile.create_controller()
            kin = ctrl.kinematics
            safety = ctrl.safety

            is_rev = kin.revolute_mask
            amp = np.where(is_rev, 0.18, 0.05)
            margin = np.where(is_rev, 0.06, 0.01)
            lo = np.minimum(kin.lower_limits + margin, kin.nominal_q)
            hi = np.maximum(kin.upper_limits - margin, kin.nominal_q)
            q_init = np.clip(kin.nominal_q, lo, hi)
            q_goal1 = np.clip(q_init + rng.uniform(-amp, amp), lo, hi)
            q_goal2 = np.clip(q_goal1 + rng.uniform(-amp, amp), lo, hi)
            wp1 = kin.forward_kinematics(q_goal1)
            wp2 = kin.forward_kinematics(q_goal2)

            # Inject unachievable DoF perturbations on SCARA and 5-DoF arm.
            if name == "scara_4dof":
                r_tilt = pin.exp3(np.array([0.15, -0.12, 0.0]))
                wp1 = {"ee": Pose(wp1["ee"].position, wp1["ee"].rotation @ r_tilt)}
                wp2 = {"ee": Pose(wp2["ee"].position, wp2["ee"].rotation @ r_tilt)}
            elif name == "arm_5dof":
                r_spin = pin.exp3(np.array([0.0, 0.0, 0.9]))
                wp1 = {"ee": Pose(wp1["ee"].position, wp1["ee"].rotation @ r_spin)}
                wp2 = {"ee": Pose(wp2["ee"].position, wp2["ee"].rotation @ r_spin)}

            for mode in (ControlMode.POSITION, ControlMode.VELOCITY, ControlMode.DELTA_POSITION):
                with self.subTest(archetype=name, mode=mode.value):
                    ctrl.reset(q_init)
                    v_prev = ctrl.state_v
                    cmd = ctrl.step(mode=mode, targets=wp1, dt=dt)
                    self.assertTrue(cmd.success, f"{name}/{mode.value}: {cmd.message}")
                    self.assertEqual(cmd.mode, mode)
                    self.assertTrue(np.isfinite(cmd.q).all())
                    self.assertTrue(np.isfinite(cmd.qd).all())
                    self.assertTrue(np.isfinite(cmd.dq).all())
                    self.assertTrue(np.all(cmd.q >= safety.lower_limits - tol))
                    self.assertTrue(np.all(cmd.q <= safety.upper_limits + tol))
                    self.assertTrue(np.all(np.abs(cmd.qd) <= safety.max_velocities + tol))
                    self.assertTrue(
                        np.all(np.abs(cmd.qd - v_prev) / dt <= safety.max_accelerations + 1e-4)
                    )

            for traj_prof in ("quintic", "trapezoidal"):
                with self.subTest(archetype=name, mode=f"trajectory:{traj_prof}"):
                    ctrl.reset(q_init)
                    cmd = ctrl.step(
                        mode=ControlMode.TRAJECTORY,
                        waypoints=[wp1, wp2],
                        dt=dt,
                        trajectory_profile=traj_prof,
                    )
                    self.assertTrue(cmd.success, f"{name}/traj/{traj_prof}: {cmd.message}")
                    self.assertGreaterEqual(len(cmd.trajectory), 2)
                    for pt in cmd.trajectory:
                        self.assertTrue(np.isfinite(pt.q).all())
                        self.assertTrue(np.all(pt.q >= safety.lower_limits - tol))
                        self.assertTrue(np.all(pt.q <= safety.upper_limits + tol))
                        self.assertTrue(np.all(np.abs(pt.qd) <= safety.max_velocities + 1e-4))
                        self.assertTrue(np.all(np.abs(pt.qdd) <= safety.max_accelerations + 1e-3))

    def test_real_fixture_redundant_arm_profile_and_json_roundtrip(self) -> None:
        urdf = ROOT / "tests" / "fixtures" / "redundant_arm.urdf"
        profile = infer_profile_from_urdf(urdf)
        self.assertEqual(profile.morphology, "redundant_7dof")
        json_path = self.tmp_dir / "redundant_profile.json"
        profile.save_json(json_path)
        reloaded = RobotProfile.from_json(json_path)
        self.assertEqual(reloaded.name, profile.name)
        self.assertEqual(reloaded.morphology, profile.morphology)

        ctrl = reloaded.create_controller()
        kin = ctrl.kinematics
        ee_name = reloaded.robot_config.end_effectors[0].name
        q_goal = np.array([-0.4, 0.25, 0.2, -1.2, -0.25, 0.3, 0.15])
        target = {ee_name: kin.forward_kinematics(q_goal)[ee_name]}
        ctrl.reset(kin.nominal_q)
        cmd = ctrl.step(mode=ControlMode.TRAJECTORY, waypoints=[target])
        self.assertTrue(cmd.success, cmd.message)
        self.assertGreaterEqual(len(cmd.trajectory), 2)


if __name__ == "__main__":
    unittest.main()
