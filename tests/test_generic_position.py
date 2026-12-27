from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pinocchio as pin

from ik import (
    EndEffectorConfig,
    GeneralPositionIK,
    Pose,
    PositionIKConfig,
    RobotConfig,
    RobotKinematics,
)


def _dual_slide_config(path: Path) -> RobotConfig:
    """Independent arms each have two redundant X slides followed by Y and Z."""
    parts = ['<robot name="dual"><link name="base_link"/>']
    for side in ("left", "right"):
        parent = "base_link"
        for i, axis in enumerate(("1 0 0", "1 0 0", "0 1 0", "0 0 1")):
            link = f"{side}_{i}"
            parts.append(
                f'<link name="{link}"/><joint name="{link}_slide" type="prismatic">'
                f'<parent link="{parent}"/><child link="{link}"/><axis xyz="{axis}"/>'
                '<limit lower="-1" upper="1" effort="5" velocity="1"/></joint>'
            )
            parent = link
    path.write_text("".join(parts) + "</robot>", encoding="utf-8")
    return RobotConfig(
        path, (EndEffectorConfig("left", "left_3"), EndEffectorConfig("right", "right_3"))
    )


class GenericPositionTests(unittest.TestCase):
    def setUp(self):
        config = RobotConfig.from_json(Path(__file__).parent / "fixtures" / "redundant_arm.json")
        self.solver = GeneralPositionIK(config)

    def test_lm_options(self):
        cfg = PositionIKConfig()
        self.assertEqual((cfg.damping_mode, cfg.trust_region_step, cfg.proximal_fallback),
                         ("marquardt", "auto", True))
        for mode in ("fixed", "relative", "marquardt"):
            replace(cfg, damping_mode=mode, trust_region_step=None, proximal_fallback=False)
        for mode in ("adaptive", "", None):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "damping_mode"):
                replace(cfg, damping_mode=mode)
        for step in ("auto", None, 0.12, 0.75):
            self.assertEqual(replace(cfg, trust_region_step=step).trust_region_step, step)
        for step in (0.0, -0.1, np.inf, -np.inf, np.nan, True, False, "0.1", "", "fixed", "AUTO"):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "trust_region_step"):
                replace(cfg, trust_region_step=step)
        with self.assertRaisesRegex(ValueError, "proximal_fallback"):
            replace(cfg, proximal_fallback=1)
        self.assertIs(cfg.wrap_full_turn_joints, False)
        for value in (1, "true", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "wrap_full_turn_joints"):
                replace(cfg, wrap_full_turn_joints=value)
        with self.assertRaisesRegex(ValueError, "wrap_full_turn_joints"):
            replace(cfg, wrap_full_turn_joints=True, backend="casadi")
        self.assertIn("adaptive", PositionIKConfig.__doc__.lower())
        self.assertIn("wrap_full_turn_joints", PositionIKConfig.__doc__)

    def test_damping_invariant_to_task_weight_scale(self):
        q = np.array([0.25, 1.19, -0.44, 0.01, -0.03, -1.23, 0.75])
        target = self.solver.forward_kinematics([1.16, 1.56, -1.35, -0.03, 0.94, -2.12, 1.6])

        def solve(mode, weight, step="auto"):
            cfg = PositionIKConfig(
                damping_mode=mode, pos_weight=weight, ori_weight=weight, trust_region_step=step,
            )
            solver = GeneralPositionIK(self.solver.robot_config, cfg)
            return solver.solve(target, q_init=q, max_restarts=0)

        # At a fixed radius, fixed damping loses its effect near extension.
        self.assertTrue(solve("fixed", 1.0, 0.5).success)
        self.assertFalse(solve("fixed", 1e8, 0.5).success)
        self.assertTrue(solve("fixed", 1.0).success)
        self.assertFalse(solve("fixed", 1e8).success)
        for mode in ("marquardt", "relative"):
            with self.subTest(mode=mode):
                normal, scaled = solve(mode, 1.0), solve(mode, 1e8)
                self.assertTrue(normal.success and scaled.success)
                self.assertLess(scaled.max_position_error, 1e-4)
                self.assertLess(scaled.max_orientation_error, 1e-4)
                np.testing.assert_allclose(scaled.q, normal.q, rtol=0, atol=1e-8)

    def test_static_target_reports_error_without_a_damping_diagonal(self):
        cfg = self.solver.robot_config
        static = EndEffectorConfig("static", cfg.base_frame, active_joints=())
        solver = GeneralPositionIK(replace(cfg, end_effectors=(*cfg.end_effectors, static)))
        for cap in (None, 0.25):
            result = solver.solve({"static": Pose.from_rpy(0, 0, 0, x=1)}, max_step_rad=cap)
            self.assertFalse(result.success)
            self.assertEqual(result.max_position_error, 1.0)

    def test_proximal_pull_recovers_without_restarts(self):
        q = np.array([-0.134, 0.109, 0.048, -0.076, -0.061, 0.075, -0.145])
        target = self.solver.forward_kinematics([-0.211, 0.237, 0.125, 0.106, 0.160, 0.238, -0.273])
        primary = GeneralPositionIK(self.solver.robot_config, PositionIKConfig(proximal_fallback=False))
        self.assertFalse(primary.solve(target, q_init=q, max_step_rad=0.25, max_restarts=0).success)
        result = self.solver.solve(target, q_init=q, max_step_rad=0.25, max_restarts=0)
        self.assertTrue(result.success, result.message)
        self.assertLess(np.max(np.abs(result.q - q)), 0.25)

    def test_bounded_restarts_escape_extended_arm_wall(self):
        q = np.array([0.141, 0.077, -0.012, -0.106, 0.040, 0.127, 0.108])
        target = self.solver.forward_kinematics([0.309, 0.192, 0.187, 0.065, -0.054, 0.317, -0.028])
        legacy = PositionIKConfig(damping_mode="fixed", trust_region_step=None, proximal_fallback=False)
        stuck = GeneralPositionIK(self.solver.robot_config, legacy).solve(target, q_init=q, max_step_rad=0.25)
        self.assertFalse(stuck.success)
        self.assertAlmostEqual(np.max(np.abs(stuck.q - q)), 0.25)
        self.assertFalse(self.solver.solve(target, q_init=q, max_step_rad=0.25, max_restarts=0).success)

        def recover(seed):
            result = self.solver.solve(target, q_init=q, max_step_rad=0.25, rng_seed=seed)
            self.assertTrue(result.success, result.message)
            self.assertLess(np.max(np.abs(result.q - q)), 0.25)
            self.assertLess(result.max_position_error, 1e-4)
            self.assertLess(result.max_orientation_error, 1e-4)
            return result.q

        first = recover(42)
        np.testing.assert_array_equal(first, recover(42))
        self.assertFalse(np.allclose(first, recover(43)))

    def test_timeout_during_proximal_pull_skips_polish_and_restarts(self):
        target = {"left": Pose.from_rpy(0, 0, 0, x=10)}
        with patch.object(self.solver, "_run_lm_attempt", wraps=self.solver._run_lm_attempt) as attempts:
            # Charge one simulated second at the start of each attempt.
            with patch("ik.position_ik.time.perf_counter", side_effect=lambda: float(attempts.call_count)):
                result = self.solver.solve(target, max_step_rad=0.25, timeout_s=2.0, max_restarts=100)
        self.assertFalse(result.success)
        self.assertIn("timeout", result.message)
        self.assertEqual(attempts.call_count, 2)
        self.assertGreater(attempts.call_args.kwargs["proximal_weight"], 0.0)

    def test_reachable_fk_pairs(self):
        rng = np.random.default_rng(2026)
        kin = self.solver.kinematics
        low, high = kin.lower_limits, kin.upper_limits
        for _ in range(20):
            q = rng.uniform(0.6 * low, 0.6 * high)
            pose = self.solver.forward_kinematics(q)["left"]
            result = self.solver.solve({"left": pose.to_matrix()}, q_init=q + rng.uniform(-.1, .1, 7))
            self.assertTrue(result.success, result.message)
            self.assertTrue(np.all(result.q <= high) and np.all(result.q >= low))
            actual = self.solver.forward_kinematics(result.q)["left"]
            self.assertLess(np.linalg.norm(actual.position - pose.position), 1e-4)
            self.assertLess(np.linalg.norm(pin.log3(actual.rotation @ pose.rotation.T)), 1e-4)

    def test_joint_overrides_validated_against_full_model(self):
        cfg = self.solver.robot_config
        for field in ("locked_joint_positions", "nominal_positions"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "joint_typo"):
                RobotKinematics(replace(cfg, **{field: {"joint_typo": 0.5}}))
        with self.assertLogs("ik.kinematics", level="WARNING") as log:
            kin = RobotKinematics(replace(cfg, locked_joint_positions={"joint_2": 0.9}))
        self.assertIn("joint_2", log.output[0])
        self.assertEqual(kin.config_fingerprint(), self.solver.kinematics.config_fingerprint())

    def test_fingerprint_and_solver_cache_cover_resolved_configuration(self):
        cfg = replace(self.solver.robot_config, base_frame="link_2")
        # Both nominal joint_1 and joint_2 are valid even though reduction locks them.
        kin = RobotKinematics(cfg)
        solver = GeneralPositionIK(cfg, kinematics=kin)
        fp = kin.config_fingerprint()
        path = solver._so_path_for_group(("left",))
        for updated in (
            replace(cfg, locked_joint_positions={"joint_1": 0.3}),
            replace(cfg, nominal_positions={"joint_4": -0.5}),
        ):
            other = GeneralPositionIK(updated)
            self.assertNotEqual(fp, other.kinematics.config_fingerprint())
            self.assertNotEqual(path, other._so_path_for_group(("left",)))
        for limits in (kin.lower_limits, kin.upper_limits):
            original = limits[0]
            limits[0] += 0.01
            self.assertNotEqual(fp, kin.config_fingerprint())
            limits[0] = original
        for field, value in (("posture_weight", 0.1), ("smooth_weight", 0.2), ("max_iterations", 121)):
            with self.subTest(field=field):
                settings = replace(solver.ik_config, **{field: value})
                other = GeneralPositionIK(cfg, settings, kinematics=kin)
                self.assertNotEqual(path, other._so_path_for_group(("left",)))

    def test_ee_prefers_body_over_joint_of_same_name(self):
        cfg = self.solver.robot_config
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "body.urdf"
            path.write_text(cfg.urdf_path.read_text().replace('"tcp"', '"joint_2"'))
            ee = EndEffectorConfig("left", "joint_2")
            kin = RobotKinematics(replace(cfg, urdf_path=path, end_effectors=(ee,)))
        self.assertEqual(kin.active_joint_names, self.solver.active_joint_names)
        self.assertEqual(kin.model.frames[kin.ee_frame_ids["left"]].type, pin.FrameType.BODY)

    def test_moving_base_jacobian_matches_finite_differences(self):
        ee = EndEffectorConfig("left", "tcp", active_joints=self.solver.active_joint_names)
        cfg = replace(self.solver.robot_config, base_frame="link_2", end_effectors=(ee,))
        solver = GeneralPositionIK(cfg, PositionIKConfig(pos_weight=1, ori_weight=1))
        kin = solver.kinematics
        q = np.array([-0.55, 0.30, 0.25, -1.10, -0.30, 0.20, 0.40])
        _, jac = kin.pose_and_jacobian_in_base(q, "left")
        h = 1e-6
        numeric = np.empty_like(jac)
        for i, delta in enumerate(h * np.eye(kin.nq)):
            plus = kin.forward_kinematics(q + delta)["left"]
            minus = kin.forward_kinematics(q - delta)["left"]
            numeric[:3, i] = (plus.position - minus.position) / (2 * h)
            numeric[3:, i] = pin.log3(plus.rotation @ minus.rotation.T) / (2 * h)
        np.testing.assert_allclose(jac, numeric, rtol=0, atol=1e-6)
        _, task_jac, *_ = solver._eval_group_errors(
            q, kin.forward_kinematics(q), kin.get_data(),
            compute_jacobians=True, v_indices=kin.ee_v_indices["left"],
        )
        np.testing.assert_allclose(task_jac, numeric, rtol=0, atol=1e-6)

    def test_orientation_reversal(self):
        q = self.solver.kinematics.nominal_q.copy()
        q[-1] = np.pi / 2
        pose = self.solver.forward_kinematics(q)["left"]
        q[-1] *= -1
        result = self.solver.solve({"left": {"pos": pose.position, "quat": 2 * pose.to_quat()}}, q_init=q)
        self.assertTrue(result.success, result.message)
        self.assertLess(result.max_orientation_error, 1e-4)

    def test_near_pi_residual_jacobian_and_convergence(self):
        kin = self.solver.kinematics
        q = kin.nominal_q.copy()
        q[-1] = (np.pi - 1e-4) / 2
        targets = self.solver.forward_kinematics(q)
        q[-1] *= -1

        def evaluate(x, with_jacobian=False):
            return self.solver._eval_group_errors(
                x, targets, kin.get_data(), compute_jacobians=with_jacobian,
                v_indices=kin.ee_v_indices["left"],
            )

        # Differentiate on one side of the log map's branch cut. J = -de/dq.
        _, jac, _, angles, _ = evaluate(q, True)
        self.assertAlmostEqual(angles["left"], np.pi - 1e-4)
        h = 1e-6
        numerical = np.column_stack([
            (evaluate(q - d)[0] - evaluate(q + d)[0]) / (2 * h) for d in h * np.eye(kin.nq)
        ])
        np.testing.assert_allclose(jac, numerical, rtol=0, atol=1e-6)
        result = self.solver.solve(targets, q_init=q, max_restarts=0)
        self.assertTrue(result.success, result.message)
        self.assertLess(result.max_position_error, 1e-4)
        self.assertLess(result.max_orientation_error, 1e-4)

    def test_near_convergence_allows_better_margin_within_tolerances(self):
        cfg = PositionIKConfig(
            posture_weight=0.112, limit_repulsion_weight=0, desired_limit_margin_rad=0,
        )
        solver = GeneralPositionIK(self.solver.robot_config, cfg)
        q = solver.kinematics.nominal_q.copy()
        q[1] = 2.7  # 0.1 rad below the limit.
        start = solver.forward_kinematics(q)["left"]
        target = Pose(start.position + [0.001, 0, 0], start.rotation)
        # This null step raises the weighted cost by ~1.2% but meets both tolerances.
        result = solver.solve(
            {"left": target}, q_init=q, max_iterations=1, max_restarts=0,
            pos_tolerance=8e-4, ori_tolerance=2.5e-3,
        )
        self.assertTrue(result.success, result.message)
        self.assertGreater(result.min_limit_margin, 0.12)
        self.assertLess(result.max_position_error, 8e-4)
        self.assertLess(result.max_orientation_error, 2.5e-3)

    def test_timeout_stops_validator_escalation(self):
        target = self.solver.forward_kinematics(self.solver.kinematics.nominal_q)
        for timeout in (0.0, -0.1, np.nan, np.inf, True, "1.0"):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                self.solver.solve(target, timeout_s=timeout)

        now = 0.0

        def reject(_q):
            nonlocal now
            now += 2.0
            return False

        with patch("ik.position_ik.time.perf_counter", side_effect=lambda: now):
            result = self.solver.solve(target, validator=reject, timeout_s=1.0)
        self.assertFalse(result.success)
        self.assertIn("timeout", result.message)
        self.assertFalse(result.candidates)
        self.assertEqual(now, 2.0)
        self.assertEqual(result.iterations, 0)

    def test_timeout_during_lm_stops_iterations_and_restarts(self):
        target = {"left": Pose.from_rpy(0, 0, 0, x=10)}
        evaluate = self.solver._eval_group_errors
        with patch.object(self.solver, "_eval_group_errors", wraps=evaluate) as calls:
            # Charge one simulated second per FK evaluation, regardless of CPU speed.
            with patch("ik.position_ik.time.perf_counter", side_effect=lambda: float(calls.call_count)):
                result = self.solver.solve(target, max_restarts=10, timeout_s=2.0)
        self.assertFalse(result.success)
        self.assertGreaterEqual(calls.call_count, 2)
        self.assertLessEqual(calls.call_count, 3)

    def test_unreachable_and_malformed(self):
        self.assertFalse(self.solver.solve({"left": Pose.from_rpy(0, 0, 0, x=10, y=0, z=0)}).success)
        with self.assertRaises(ValueError):
            Pose.from_pos_quat([0, 0, 0], [0, 0, 0, 0])


class RotaryJointTests(unittest.TestCase):
    def _config(self, kind="revolute", *, active=("yaw",), limit=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "rotary.urdf"
        if limit is None:
            limit = f'<limit lower="{-np.pi}" upper="{np.pi}" effort="5" velocity="2"/>'
        path.write_text(f"""<robot name="rotary">
          <link name="base_link"/><link name="rotor"/><link name="slide"/><link name="wrist"/><link name="tcp"/>
          <joint name="yaw" type="{kind}">
            <parent link="base_link"/><child link="rotor"/><axis xyz="0 0 1"/>{limit}
          </joint>
          <joint name="lift" type="prismatic">
            <parent link="rotor"/><child link="slide"/><origin xyz="1 0 0"/><axis xyz="0 0 1"/>
            <limit lower="-5" upper="5" effort="5" velocity="1"/>
          </joint>
          <joint name="pitch" type="revolute">
            <parent link="slide"/><child link="wrist"/><axis xyz="0 1 0"/>
            <limit lower="-1" upper="1" effort="5" velocity="1"/>
          </joint>
          <joint name="roll" type="revolute">
            <parent link="wrist"/><child link="tcp"/><axis xyz="1 0 0"/>
            <limit lower="-1" upper="1" effort="5" velocity="1"/>
          </joint>
        </robot>""", encoding="utf-8")
        return RobotConfig(path, (EndEffectorConfig("tip", "tcp", active_joints=active),))

    def test_auto_expands_on_linear_yaw_but_respects_step_box(self):
        robot = self._config()
        for step, cap, expected in (("auto", None, 1.5), (0.5, None, 1.0), ("auto", 0.3, 0.3)):
            with self.subTest(step=step, cap=cap):
                cfg = PositionIKConfig(pos_weight=0, trust_region_step=step, proximal_fallback=False)
                solver = GeneralPositionIK(robot, cfg)
                target = solver.forward_kinematics([2.2])
                result = solver.solve(target, max_iterations=2, max_restarts=0, max_step_rad=cap)
                self.assertAlmostEqual(result.q[0], expected)
                if cap is not None:
                    self.assertLessEqual(abs(result.q[0]), cap)

    def test_auto_shrinks_on_rejection_and_poor_agreement(self):
        solver = GeneralPositionIK(self._config(), PositionIKConfig(ori_weight=0))
        target = {"tip": Pose.from_rpy(0, 0, 0, x=3, y=3)}
        with patch.object(solver, "_eval_group_errors", wraps=solver._eval_group_errors) as calls:
            solver.solve(target, max_iterations=3, max_restarts=0)
        trials = [c.args[0][0] for c in calls.call_args_list if not c.kwargs["compute_jacobians"]]
        # Good agreement expands the radius to 1.0. Rejection at 1.5 restores
        # the 0.5 floor. Poor agreement at 1.0 and another rejection keep it there.
        np.testing.assert_allclose(trials[:5], [0.5, 1.5, 1.0, 0.5, 0.5])

    def test_continuous_loading_and_locking(self):
        robot = self._config("continuous", limit="")
        source = robot.urdf_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "bounded independent scalar joints"):
            RobotKinematics(robot, strict_urdf_check=True)
        kin = RobotKinematics(robot)
        self.assertEqual(robot.urdf_path.read_bytes(), source)
        self.assertEqual(kin.urdf_sha256, hashlib.sha256(source).hexdigest())
        self.assertEqual((kin.nq, kin.nv), (1, 1))
        self.assertEqual(kin.continuous_joint_names, ("yaw",))
        np.testing.assert_array_equal(kin.continuous_mask, [True])
        self.assertEqual(kin.velocity_limits[0], 0.0)
        fingerprint = kin.config_fingerprint()
        self.assertNotEqual(fingerprint, RobotKinematics(self._config()).config_fingerprint())
        with patch.object(kin, "continuous_joint_names", ()):
            self.assertNotEqual(fingerprint, kin.config_fingerprint())
        ee = EndEffectorConfig("tip", "tcp", active_joints=("lift",))
        locked = RobotKinematics(replace(robot, end_effectors=(ee,), locked_joint_positions={"yaw": 0.7}))
        self.assertEqual(locked.continuous_joint_names, ())
        np.testing.assert_allclose(
            locked.forward_kinematics([0])["tip"].to_matrix(),
            kin.forward_kinematics([0.7])["tip"].to_matrix(),
        )

    def test_seam_crossing_and_strict_step_cap(self):
        def validator(q):
            self.assertTrue(-np.pi <= q[0] < np.pi)
            return True

        start, end = np.pi - 0.04, -np.pi + 0.04
        for kind in ("revolute", "continuous"):
            with self.subTest(kind=kind):
                robot = self._config(kind)
                solver = GeneralPositionIK(robot)
                target = solver.forward_kinematics([end])
                if kind == "revolute":
                    blocked = solver.solve(target, q_init=[start], max_step_rad=0.1)
                    self.assertFalse(blocked.success)
                    self.assertLessEqual(blocked.q[0], np.pi)
                    solver = GeneralPositionIK(robot, PositionIKConfig(wrap_full_turn_joints=True))
                self.assertEqual(solver.kinematics.velocity_limits[0], 2.0)
                result = solver.solve(target, q_init=[start], max_restarts=0, validator=validator)
                self.assertTrue(result.success, result.message)
                self.assertAlmostEqual(result.q[0], end, delta=1e-4)
                self.assertEqual(result.min_limit_margin, np.inf)
                with np.errstate(invalid="raise"):
                    diverse = solver.solve(target, q_init=[start], diversity=True, validator=validator)
                self.assertTrue(diverse.success, diverse.message)
                for candidate in diverse.candidates:
                    self.assertTrue(-np.pi <= candidate.q[0] < np.pi)
                bounded = solver.solve(target, q_init=[start], max_step_rad=0.1)
                self.assertTrue(bounded.success, bounded.message)
                self.assertGreater(bounded.q[0], np.pi)
                self.assertLessEqual(abs(bounded.q[0] - start), 0.1)
                self.assertEqual(bounded.min_limit_margin, np.inf)
                # The return trip hits the step box. Reuse the unwrapped result as input.
                back = solver.solve(
                    solver.forward_kinematics([start]), q_init=bounded.joint_positions, max_step_rad=0.06,
                )
                self.assertFalse(back.success)
                self.assertLess(back.q[0], np.pi)
                self.assertLessEqual(abs(back.q[0] - bounded.q[0]), 0.06)

    def test_wrapped_only_step_box_does_not_trigger_margin_restarts(self):
        solver = GeneralPositionIK(self._config("continuous"), PositionIKConfig(proximal_fallback=False))
        start = [np.pi + 0.2]
        result = solver.solve(solver.forward_kinematics(start), q_init=start, max_step_rad=0.05)
        self.assertTrue(result.success, result.message)
        self.assertEqual(result.iterations, 0)
        np.testing.assert_array_equal(result.q, start)

    def test_full_turn_excludes_slides_and_short_spans_during_polish(self):
        cfg = PositionIKConfig(wrap_full_turn_joints=True, ori_weight=0, limit_repulsion_weight=0)
        solver = GeneralPositionIK(self._config(active=None), cfg)
        np.testing.assert_array_equal(solver.kinematics.revolute_mask, [True, False, True, True])
        np.testing.assert_array_equal(solver._wrapped_mask(), [True, False, False, False])
        target = solver.forward_kinematics([0.05, 0.2, 0, 0])
        with np.errstate(invalid="raise"):
            result = solver.solve(target, q_init={"roll": 0.99}, max_restarts=0)
        self.assertTrue(result.success, result.message)
        self.assertGreater(result.min_limit_margin, 0.1)
        self.assertAlmostEqual(result.min_limit_margin, 1 - abs(result.q[-1]))

    def test_full_turn_nearest_equivalent_and_roundoff_gap(self):
        solver = GeneralPositionIK(self._config(), PositionIKConfig(wrap_full_turn_joints=True))
        kin = solver.kinematics
        kin.upper_limits[0] = 2 * np.pi
        anchor = np.array([2 * np.pi - 0.1])
        wrap = solver._wrap_angles_for_limits
        q = wrap(np.array([-0.2]), solver._wrapped_mask(), anchor, None)
        self.assertAlmostEqual(q[0], 2 * np.pi - 0.2)
        kin.upper_limits[0] = np.pi - 5e-7
        q = wrap(np.array([np.pi - 1e-7]), solver._wrapped_mask(), np.array([np.pi - 0.1]), None)
        self.assertTrue(-np.pi <= q[0] <= kin.upper_limits[0])
        target = solver.forward_kinematics([np.pi - 1e-7])
        result = solver.solve(target, q_init=[np.pi - 0.04], pos_tolerance=1e-9, max_restarts=0)
        self.assertFalse(result.success)
        actual = solver.forward_kinematics(result.q)["tip"]
        self.assertAlmostEqual(result.max_position_error, np.linalg.norm(actual.position - target["tip"].position))


class IndependentArmTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        config = _dual_slide_config(Path(tmp.name) / "dual.urdf")
        self.solver = GeneralPositionIK(
            config, PositionIKConfig(ori_weight=0, desired_limit_margin_rad=0)
        )
        self.targets = {"left": Pose.identity(), "right": Pose.from_rpy(0, 0, 0, x=0.35)}

    def test_auto_trust_region_follows_step_cap(self):
        cfg = replace(self.solver.ik_config, proximal_fallback=False)
        solver = GeneralPositionIK(self.solver.robot_config, cfg)
        target = {"left": Pose.from_rpy(0, 0, 0, y=0.9)}
        for cap, expected in ((None, 0.5), (0.25, 0.12)):
            with self.subTest(cap=cap):
                result = solver.solve(target, max_step_rad=cap, max_iterations=1, max_restarts=0)
                self.assertAlmostEqual(result.q[2], expected)

    def test_trial_step_override_and_proximal_task_cost(self):
        kin = self.solver.kinematics
        seed = kin.nominal_q.copy()
        seed[2] = 0.45
        target = {"left": Pose.from_rpy(0, 0, 0, y=0.5)}

        def attempt(**kwargs):
            return self.solver._run_lm_attempt(
                target, seed, kin.nominal_q, kin.ee_q_indices["left"], kin.ee_v_indices["left"],
                kin.lower_limits, kin.upper_limits, max_iter=1, pos_tol=1e-4, ori_tol=1e-4,
                proximal_weight=100.0, **kwargs,
            )

        # Pulling the slide toward zero decreases the objective while raising task error.
        self.assertAlmostEqual(attempt(trust_region_step=0.12)[0][2], 0.45 - 0.12)
        self.assertAlmostEqual(attempt(trust_region_step=0.03)[0][2], 0.45 - 0.03)
        q, _, ok, pe, _, cost = attempt(trust_region_step=None)
        self.assertFalse(ok)
        self.assertAlmostEqual(q[2], 0.25, places=3)
        self.assertAlmostEqual(cost, self.solver.ik_config.pos_weight * pe["left"] ** 2)

        seed[2] = 0.95
        self.assertAlmostEqual(attempt()[0][2], 0.95 - 0.5)
        self.assertAlmostEqual(attempt(trust_region_step="auto")[0][2], 0.95 - 0.5)

    def test_step_cap_is_strict_at_both_walls(self):
        rng = np.random.default_rng(17)
        cap = 0.1
        target = {"left": Pose.from_rpy(0, 0, 0, x=3, y=-3, z=3)}
        for q in rng.uniform(-0.7, 0.7, (32, self.solver.nq)):
            result = self.solver.solve(target, q_init=q, max_step_rad=cap, max_restarts=0)
            jump = result.q - q
            self.assertLessEqual(np.max(np.abs(jump)), cap)
            np.testing.assert_allclose(jump[:4], [cap, cap, -cap, cap], rtol=0, atol=1e-15)
            np.testing.assert_array_equal(result.q[4:], q[4:])

    def test_auto_discovery_rejects_non_ancestor_base(self):
        cfg = self.solver.robot_config
        with self.assertRaisesRegex(ValueError, "not a kinematic descendant of base_frame"):
            RobotKinematics(replace(cfg, base_frame="left_0", end_effectors=cfg.end_effectors[1:]))

    def test_casadi_receives_dynamic_group_bounds_and_preserves_other_arm(self):
        # Check the compiled function interface even when CasADi is unavailable.
        with patch.object(GeneralPositionIK, "_init_casadi_backends"):
            solver = GeneralPositionIK(self.solver.robot_config, PositionIKConfig(backend="casadi"))
        q = np.array([0.1, 0.2, 0.3, 0.4, 0.05, 0.05, 0, 0])
        calls = []

        def right_solver(pos, rot, q_base, lbx, ubx):
            calls.append((q_base, lbx, ubx))
            return np.clip([0.175, 0.175, 0, 0], lbx, ubx)

        solver._casadi_solvers[("right",)] = right_solver
        for cap in (0.1, 0.2):
            result = solver.solve({"right": self.targets["right"]}, q_init=q, max_step_rad=cap)
            self.assertEqual(result.success, cap == 0.2)
            np.testing.assert_array_equal(result.q[:4], q[:4])
            q_base, lbx, ubx = calls[-1]
            np.testing.assert_array_equal(q_base, q)
            np.testing.assert_allclose(lbx, q[4:] - cap)
            np.testing.assert_allclose(ubx, q[4:] + cap)

    def test_nullspace_keeps_blocked_joint_pinned(self):
        result = self.solver.solve(
            {"left": Pose.from_rpy(0, 0, 0, x=1.1)}, q_init={"left_0_slide": 1.0},
            max_iterations=1, max_restarts=0,
        )
        self.assertTrue(result.success, result.message)
        self.assertEqual(result.q[0], 1.0)
        self.assertAlmostEqual(result.q[1], 0.1, places=5)

    def test_timeout_stops_polishing_and_nullspace_walks(self):
        cfg = PositionIKConfig(ori_weight=0, limit_repulsion_weight=0)
        solver = GeneralPositionIK(self.solver.robot_config, cfg)
        target = {"left": Pose.from_rpy(0, 0, 0, x=1.0)}
        for method, seed in (
            ("_polish_limit_margin", {"left_0_slide": 0.95}),
            ("_sample_nullspace_branches", {}),
        ):
            # Start charging the clock only when the selected stage begins.
            elapsed = 0.0
            evaluate = solver._eval_group_errors

            def timed_eval(*args, **kwargs):
                nonlocal elapsed
                if stage.called:
                    elapsed += 1.0
                return evaluate(*args, **kwargs)

            with (
                self.subTest(method=method),
                patch.object(solver, method, wraps=getattr(solver, method)) as stage,
                patch.object(solver, "_eval_group_errors", side_effect=timed_eval),
                patch("ik.position_ik.time.perf_counter", side_effect=lambda: elapsed),
            ):
                result = solver.solve(
                    target, q_init=seed, max_restarts=0, diversity=not seed, timeout_s=2.0
                )
                self.assertTrue(result.success, result.message)
                self.assertIn("timeout", result.message)
                self.assertEqual(elapsed, 2.0)
                self.assertLess(result.max_position_error, cfg.pos_tolerance)
                self.assertLess(result.max_orientation_error, cfg.ori_tolerance)

    def test_timeout_during_restart_preserves_low_margin_solution(self):
        solver = GeneralPositionIK(self.solver.robot_config, PositionIKConfig(ori_weight=0))
        seed = {"left_0_slide": 0.95}
        target = {"left": Pose.from_rpy(0, 0, 0, x=0.95)}
        # Attempt zero is exact but near a limit. The nominal restart consumes the budget.
        with (
            patch.object(solver, "_run_lm_attempt", wraps=solver._run_lm_attempt) as attempts,
            patch("ik.position_ik.time.perf_counter", side_effect=lambda: float(attempts.call_count)),
        ):
            result = solver.solve(target, q_init=seed, timeout_s=2.0)
        self.assertEqual(attempts.call_count, 2)
        self.assertTrue(result.success, result.message)
        self.assertEqual(result.message, "converged (timeout before optional refinement)")
        self.assertEqual(result.q[0], 0.95)
        self.assertLess(result.max_position_error, solver.ik_config.pos_tolerance)
        np.testing.assert_array_equal(result.candidates[0].q, result.q)

    def test_timeout_cannot_skip_a_group_or_validator(self):
        for targets, validator in (
            (self.targets, None),
            ({"left": Pose.identity()}, lambda _: self.fail("validator started after timeout")),
        ):
            with (
                self.subTest(groups=len(targets)),
                patch.object(self.solver, "_run_lm_attempt", wraps=self.solver._run_lm_attempt) as attempts,
                patch("ik.position_ik.time.perf_counter", side_effect=lambda: float(attempts.call_count)),
            ):
                result = self.solver.solve(targets, validator=validator, timeout_s=1.0)
                self.assertFalse(result.success)
                self.assertIn("timeout", result.message)
                self.assertFalse(result.candidates)

    def test_validator_backtracks_and_checks_merged_candidates(self):
        # Once the right TCP moves, constrain the left pair's internal posture.
        # Requiring a shift forces backtracking. Forbidding it tests merged variants.
        for require_shift in (True, False):
            def validator(q):
                if q[4] + q[5] < 0.2:
                    return True
                if require_shift:
                    return abs(q[0]) > 0.05 and abs(q[4] - q[5]) > 0.45
                return abs(q[0]) <= 0.05

            with self.subTest(require_shift=require_shift):
                result = self.solver.solve(
                    self.targets, validator=validator, diversity=not require_shift
                )
                self.assertTrue(result.success, result.message)
                self.assertTrue(validator(result.q))
                self.assertGreaterEqual(len(result.candidates), 1 if require_shift else 2)
                for candidate in result.candidates:
                    self.assertTrue(validator(candidate.q))
                    poses = self.solver.forward_kinematics(candidate.q)
                    for name, target in self.targets.items():
                        np.testing.assert_allclose(poses[name].position, target.position, atol=1e-4)

    def test_restart_seed_controls_diversity(self):
        def samples(**kwargs):
            result = self.solver.solve({"left": self.targets["left"]}, diversity=True, **kwargs)
            self.assertTrue(result.success, result.message)
            return [c.q[0] for c in result.candidates]

        default = samples()
        other = samples(rng_seed=43)
        self.assertEqual(default, samples(rng_seed=42))
        self.assertEqual(other, samples(rng_seed=43))
        self.assertNotEqual(default, other)
        with patch("ik.position_ik.np.random.default_rng", return_value=np.random.default_rng(1)) as make_rng:
            samples(rng_seed=None)
            make_rng.assert_called_once_with(None)

    def test_eval_group_errors_optional_residual(self):
        kin = self.solver.kinematics
        q = kin.nominal_q.copy()
        q[0] = 0.3
        q[1] = -0.2
        full = self.solver._eval_group_errors(
            q, {"left": self.targets["left"]}, kin.get_data(),
            compute_jacobians=False, v_indices=kin.ee_v_indices["left"],
        )
        compact = self.solver._eval_group_errors(
            q, {"left": self.targets["left"]}, kin.get_data(),
            compute_jacobians=False, v_indices=kin.ee_v_indices["left"], need_residual=False,
        )
        self.assertGreater(full[0].size, 0)
        self.assertEqual(compact[0].size, 0)
        self.assertIsNone(compact[1])
        self.assertEqual(compact[2], full[2])
        self.assertEqual(compact[3], full[3])
        self.assertAlmostEqual(compact[4], full[4], places=15)

    def test_multistart_stagnation_bailout_scoped_to_nonfinal_uncapped_attempts(self):
        kin = self.solver.kinematics
        # Unreachable target beyond the joint box causes a flat stall unless bailed out.
        target = {"left": Pose.from_rpy(0, 0, 0, x=5.0)}
        calls = []
        orig_attempt = self.solver._run_lm_attempt

        def record_attempt(*args, **kwargs):
            calls.append((kwargs["max_iter"], kwargs["stagnation_window"]))
            return orig_attempt(*args, **kwargs)

        with patch.object(self.solver, "_run_lm_attempt", side_effect=record_attempt):
            self.solver.solve(target, max_iterations=100, max_restarts=2)
        self.assertEqual(calls, [(40, 8), (40, 8), (100, None)])

        calls.clear()
        with patch.object(self.solver, "_run_lm_attempt", side_effect=record_attempt):
            self.solver.solve(target, max_iterations=20, max_restarts=1)
        self.assertEqual(calls, [(20, 8), (20, None)])

        calls.clear()
        with patch.object(self.solver, "_run_lm_attempt", side_effect=record_attempt):
            self.solver.solve(target, max_iterations=100, max_restarts=0)
        self.assertEqual(calls, [(100, None)])

        calls.clear()
        with patch.object(self.solver, "_run_lm_attempt", side_effect=record_attempt):
            self.solver.solve(target, max_iterations=100, max_restarts=2, max_step_rad=0.25)
        self.assertTrue(all(win is None for _, win in calls))
        self.assertTrue(calls)

        # Verify stagnation actually exits early at the window boundary on a flat descent.
        arm = GeneralPositionIK(RobotConfig.from_json(Path(__file__).parent / "fixtures" / "redundant_arm.json"))
        flat = {"left": Pose.from_rpy(0, 0, 0, x=10.0)}
        arm_kin = arm.kinematics
        q_seed = arm_kin.nominal_q.copy()
        orig_eval = arm._eval_group_errors
        step_idx = [0]

        def slow_eval(q_vec, *args, **kwargs):
            r_v, j_m, pe, oe, tc = orig_eval(q_vec, *args, **kwargs)
            if not kwargs.get("compute_jacobians"):
                step_idx[0] += 1
                # Force tiny strictly decreasing cost so every trial accepts with <5% drop.
                tc = 100.0 - 1e-4 * step_idx[0]
            else:
                tc = 100.0 - 1e-4 * step_idx[0]
            return r_v, j_m, pe, oe, tc

        with patch.object(arm, "_eval_group_errors", side_effect=slow_eval):
            _, iters, ok, _, _, _ = arm._run_lm_attempt(
                flat, q_seed, q_seed, arm_kin.ee_q_indices["left"], arm_kin.ee_v_indices["left"],
                arm_kin.lower_limits, arm_kin.upper_limits, max_iter=40,
                pos_tol=1e-4, ori_tol=1e-4, stagnation_window=8,
            )
        self.assertFalse(ok)
        self.assertEqual(iters, 8)


def _write_scara_4dof_urdf(path: Path) -> None:
    path.write_text(
        """<?xml version="1.0"?>
<robot name="scara_4dof">
  <link name="world"/><link name="base_link"/>
  <link name="l1"/><link name="l2"/><link name="l3"/><link name="tcp"/>
  <joint name="world_fixed" type="fixed">
    <parent link="world"/><child link="base_link"/>
  </joint>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.2"/><axis xyz="0 0 1"/>
    <limit lower="-2.8" upper="2.8" effort="30" velocity="3.0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0.35 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.6" upper="2.6" effort="20" velocity="3.0"/>
  </joint>
  <joint name="j3_z" type="prismatic">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0.25 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-0.25" upper="0.25" effort="20" velocity="1.0"/>
  </joint>
  <joint name="j4_yaw" type="revolute">
    <parent link="l3"/><child link="tcp"/>
    <origin xyz="0 0 -0.05"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="4.0"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )


def _write_arm_5dof_urdf(path: Path) -> None:
    path.write_text(
        """<?xml version="1.0"?>
<robot name="arm_5dof">
  <link name="base_link"/>
  <link name="l1"/><link name="l2"/><link name="l3"/><link name="l4"/><link name="tcp"/>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.15"/><axis xyz="0 0 1"/>
    <limit lower="-3.1" upper="3.1" effort="40" velocity="3.0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="40" velocity="3.0"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0 0 0.35"/><axis xyz="0 1 0"/>
    <limit lower="-2.4" upper="2.4" effort="30" velocity="3.0"/>
  </joint>
  <joint name="j4" type="revolute">
    <parent link="l3"/><child link="l4"/>
    <origin xyz="0.30 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-2.8" upper="2.8" effort="20" velocity="3.5"/>
  </joint>
  <joint name="j5" type="revolute">
    <parent link="l4"/><child link="tcp"/>
    <origin xyz="0.08 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="15" velocity="4.0"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )


def _write_mobile_rail_arm_urdf(path: Path) -> None:
    path.write_text(
        """<?xml version="1.0"?>
<robot name="mobile_rail_arm">
  <link name="base_link"/><link name="rail_x"/><link name="lift_z"/>
  <link name="l1"/><link name="l2"/><link name="l3"/><link name="l4"/><link name="l5"/><link name="tcp"/>
  <joint name="rail_x" type="prismatic">
    <parent link="base_link"/><child link="rail_x"/>
    <axis xyz="1 0 0"/><limit lower="-1.5" upper="1.5" effort="100" velocity="1.0"/>
  </joint>
  <joint name="lift_z" type="prismatic">
    <parent link="rail_x"/><child link="lift_z"/>
    <origin xyz="0 0 0.3"/><axis xyz="0 0 1"/>
    <limit lower="-0.4" upper="0.8" effort="100" velocity="0.6"/>
  </joint>
  <joint name="j1" type="revolute">
    <parent link="lift_z"/><child link="l1"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="40" velocity="3.0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 1 0"/>
    <limit lower="-2.4" upper="2.4" effort="40" velocity="3.0"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0 0 0.35"/><axis xyz="0 1 0"/>
    <limit lower="-2.4" upper="2.4" effort="30" velocity="3.0"/>
  </joint>
  <joint name="j4" type="revolute">
    <parent link="l3"/><child link="l4"/>
    <origin xyz="0.30 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-3.14" upper="3.14" effort="20" velocity="3.5"/>
  </joint>
  <joint name="j5" type="revolute">
    <parent link="l4"/><child link="l5"/>
    <origin xyz="0.08 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="20" velocity="3.5"/>
  </joint>
  <joint name="j6" type="revolute">
    <parent link="l5"/><child link="tcp"/>
    <origin xyz="0.06 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-3.14" upper="3.14" effort="15" velocity="4.0"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )


class MorphologyAndTaskMaskTests(unittest.TestCase):
    def test_from_urdf_auto_discovery_and_joint_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            scara_path = tmp_dir / "scara.urdf"
            arm5_path = tmp_dir / "arm5.urdf"
            rail_path = tmp_dir / "rail.urdf"
            _write_scara_4dof_urdf(scara_path)
            _write_arm_5dof_urdf(arm5_path)
            _write_mobile_rail_arm_urdf(rail_path)

            cfg_scara = RobotConfig.from_urdf(scara_path, auto_task_mode=True)
            self.assertEqual(cfg_scara.base_frame, "base_link")
            self.assertEqual(len(cfg_scara.end_effectors), 1)
            self.assertEqual(cfg_scara.end_effectors[0].frame_name, "tcp")
            self.assertEqual(cfg_scara.end_effectors[0].task_mode, "position_yaw")

            kin_scara = RobotKinematics(cfg_scara)
            self.assertTrue(kin_scara.is_mixed_chain)
            self.assertEqual(
                kin_scara.joint_types,
                {"j1": "revolute", "j2": "revolute", "j3_z": "prismatic", "j4_yaw": "revolute"},
            )
            np.testing.assert_array_equal(kin_scara.prismatic_mask, [False, False, True, False])

            cfg_arm5 = RobotConfig.from_urdf(arm5_path, ee_names=["suction"], auto_task_mode=True)
            self.assertEqual(cfg_arm5.end_effectors[0].name, "suction")
            self.assertEqual(cfg_arm5.end_effectors[0].task_mode, "axis_free")

            cfg_rail = RobotConfig.from_urdf(rail_path, ee_frames={"ee": "tcp"}, auto_task_mode=True)
            self.assertEqual(cfg_rail.end_effectors[0].task_mode, "pose")
            kin_rail = RobotKinematics(cfg_rail)
            self.assertTrue(kin_rail.is_mixed_chain)
            self.assertEqual(kin_rail.nq, 8)

            # Naming a joint directly in ee_frames must still infer chain DoFs properly
            cfg_joint_ee = RobotConfig.from_urdf(rail_path, ee_frames={"ee": "j6"}, auto_task_mode=True)
            self.assertEqual(cfg_joint_ee.end_effectors[0].task_mode, "pose")

    def test_axis_free_jacobian_matches_finite_differences_and_spin_invariant(self):
        cfg = RobotConfig.from_json(Path(__file__).parent / "fixtures" / "redundant_arm.json")
        solver = GeneralPositionIK(cfg, PositionIKConfig(task_mode="axis_free"))
        kin = solver.kinematics
        q_tgt = np.array([0.5, -0.8, 0.4, -1.2, 0.3, 0.6, -0.5])
        target = solver.forward_kinematics(q_tgt)
        # Spin target arbitrarily about its tool Z-axis — axis_free residual must be unchanged.
        rz = Pose.from_rpy(0, 0, 117.0, degrees=True).rotation
        spun_target = {"left": Pose(target["left"].position, target["left"].rotation @ rz)}

        q_eval = np.array([-0.4, 0.3, -0.5, -0.6, 0.2, -0.4, 0.7])
        r0, j0, pe0, oe0, c0 = solver._eval_group_errors(
            q_eval, target, kin.get_data(), compute_jacobians=True, v_indices=kin.ee_v_indices["left"]
        )
        r1, j1, pe1, oe1, c1 = solver._eval_group_errors(
            q_eval, spun_target, kin.get_data(), compute_jacobians=True, v_indices=kin.ee_v_indices["left"]
        )
        self.assertEqual(r0.shape, (5,))
        self.assertEqual(j0.shape, (5, 7))
        self.assertAlmostEqual(oe0["left"], oe1["left"], places=12)
        self.assertAlmostEqual(c0, c1, places=12)

        h = 1e-6
        numerical = np.column_stack([
            (
                solver._eval_group_errors(
                    q_eval - d, target, kin.get_data(),
                    compute_jacobians=False, v_indices=kin.ee_v_indices["left"],
                )[0]
                - solver._eval_group_errors(
                    q_eval + d, target, kin.get_data(),
                    compute_jacobians=False, v_indices=kin.ee_v_indices["left"],
                )[0]
            ) / (2.0 * h)
            for d in h * np.eye(kin.nq)
        ])
        np.testing.assert_allclose(j0, numerical, rtol=0, atol=1e-6)

    def test_scara_4dof_and_5dof_axis_free_solve_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            scara_path = tmp_dir / "scara.urdf"
            arm5_path = tmp_dir / "arm5.urdf"
            _write_scara_4dof_urdf(scara_path)
            _write_arm_5dof_urdf(arm5_path)

            # 4-DoF SCARA: position_yaw (4D) and position_only (3D)
            scara_cfg = RobotConfig.from_urdf(scara_path, auto_task_mode=True)
            scara_ik = GeneralPositionIK(scara_cfg)
            q_s = np.array([0.7, -1.1, 0.12, 0.9])
            tgt_s = scara_ik.forward_kinematics(q_s)["tcp"]
            res_4d = scara_ik.solve({"tcp": tgt_s}, q_init=np.zeros(4))
            self.assertTrue(res_4d.success, res_4d.message)
            self.assertLess(res_4d.max_position_error, 1e-4)
            self.assertLess(res_4d.max_orientation_error, 1e-4)

            res_3d = scara_ik.solve({"tcp": tgt_s}, q_init=np.zeros(4), task_mode="position_only")
            self.assertTrue(res_3d.success, res_3d.message)
            self.assertLess(res_3d.max_position_error, 1e-4)
            self.assertEqual(res_3d.max_orientation_error, 0.0)

            # Custom 6-vector weights matching position_yaw
            res_custom = scara_ik.solve(
                {"tcp": tgt_s}, q_init=np.zeros(4), task_weights=(1, 1, 1, 0, 0, 1)
            )
            self.assertTrue(res_custom.success, res_custom.message)
            self.assertLess(res_custom.max_position_error, 1e-4)
            self.assertLess(res_custom.max_orientation_error, 1e-4)

            # 5-DoF arm: 5D axis_free ignores arbitrary spin about tool Z
            arm5_cfg = RobotConfig.from_urdf(arm5_path, auto_task_mode=True)
            arm5_ik = GeneralPositionIK(arm5_cfg)
            q_5 = np.array([0.6, -0.5, 1.0, 0.4, -0.7])
            p_5 = arm5_ik.forward_kinematics(q_5)["tcp"]
            rz = Pose.from_rpy(0, 0, 135.0, degrees=True).rotation
            spun = Pose(p_5.position, p_5.rotation @ rz)
            res_5d = arm5_ik.solve({"tcp": spun}, q_init=np.zeros(5))
            self.assertTrue(res_5d.success, res_5d.message)
            self.assertLess(res_5d.max_position_error, 1e-4)
            self.assertLess(res_5d.max_orientation_error, 1e-4)
            actual = arm5_ik.forward_kinematics(res_5d.q)["tcp"]
            self.assertGreater(float(np.dot(actual.rotation[:, 2], spun.rotation[:, 2])), 1.0 - 1e-7)

    def test_mixed_prismatic_revolute_step_caps_and_convergence(self):
        with tempfile.TemporaryDirectory() as tmp:
            rail_path = Path(tmp) / "rail.urdf"
            _write_mobile_rail_arm_urdf(rail_path)
            cfg = RobotConfig.from_urdf(rail_path, ee_frames={"ee": "tcp"})
            solver = GeneralPositionIK(cfg)
            q_goal = np.array([0.6, 0.25, 0.4, -0.5, 0.8, 0.3, -0.4, 0.5])
            target = solver.forward_kinematics(q_goal)

            res = solver.solve(target, q_init=np.zeros(8))
            self.assertTrue(res.success, res.message)
            self.assertLess(res.max_position_error, 1e-4)
            self.assertLess(res.max_orientation_error, 1e-4)

            # Separate prismatic meter cap vs revolute radian cap
            far_target = {"ee": Pose.from_rpy(0, 0, 0, x=3.0, y=0.0, z=2.0)}
            capped = solver.solve(
                far_target, q_init=np.zeros(8), max_step_rad=0.2, max_step_m=0.05, max_restarts=0
            )
            self.assertLessEqual(float(np.max(np.abs(capped.q[:2]))), 0.05 + 1e-12)
            self.assertLessEqual(float(np.max(np.abs(capped.q[2:]))), 0.2 + 1e-12)

            # Prismatic margin of 0.04m (= 0.16 rad-eq >= 0.10) must not trigger spurious restarts
            q_near_rail = np.array([0.0, -0.36, 0.2, -0.4, 0.7, 0.2, -0.3, 0.3])
            near_target = solver.forward_kinematics(q_near_rail)
            with patch.object(solver, "_run_lm_attempt", wraps=solver._run_lm_attempt) as attempts:
                res_near = solver.solve(near_target, q_init=q_near_rail + np.array([0.0, 0.02, 0.05, 0, 0, 0, 0, 0]))
            self.assertTrue(res_near.success, res_near.message)
            self.assertEqual(attempts.call_count, 1)

            # Invalid task_mode / task_weights rejected
            with self.assertRaises(ValueError):
                PositionIKConfig(task_mode="invalid_mode")
            with self.assertRaises(ValueError):
                PositionIKConfig(task_weights=(0, 0, 0, 0, 0, 0))
            with self.assertRaises(ValueError):
                PositionIKConfig(max_step_m=-0.1)
