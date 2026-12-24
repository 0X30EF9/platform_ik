from dataclasses import replace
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

    def test_damping_invariant_to_task_weight_scale(self):
        q = np.array([0.25, 1.19, -0.44, 0.01, -0.03, -1.23, 0.75])
        target = self.solver.forward_kinematics([1.16, 1.56, -1.35, -0.03, 0.94, -2.12, 1.6])

        def solve(mode, weight):
            cfg = PositionIKConfig(damping_mode=mode, pos_weight=weight, ori_weight=weight)
            solver = GeneralPositionIK(self.solver.robot_config, cfg)
            return solver.solve(target, q_init=q, max_restarts=0)

        # Fixed damping loses its effect near extension at the default lambda bounds.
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
