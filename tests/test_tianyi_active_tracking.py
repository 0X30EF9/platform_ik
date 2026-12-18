"""End-to-end checks of causal, guarded TY2 paired IK and MuJoCo tracking."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ik.tianyi.active_tracking_eval import compare, right_shoulder, shoulder_comparison
from ik.tianyi.collision import CollisionChecker
from ik.tianyi.sim import DEMO, Simulation
from ik.tianyi.tracking import (
    BODY, DURATION, HZ, MAX_ACCEL, MAX_SPEED, mixed, reference, run, stop_start,
)


class ActiveTrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = HZ * DURATION
        cls.substeps = round(DURATION / Simulation().dt)

    def test_clear_paths_match_all_passive_metrics(self):
        checker = CollisionChecker()
        for path in (reference, mixed, stop_start):
            with self.subTest(path=path.__name__):
                pair = compare(path, checker)
                self.assertTrue(pair["unchanged_tracking_and_guard"])
                active = pair["active"]
                self.assertEqual(active["active"]["adjusted_frames"], 0)
                self.assertEqual(active["pair_holds"], 0)
                self.assertEqual(active["guard"]["physics_segments"], self.substeps)

    def test_right_upper_arm_clears_shoulder_without_losing_tcp(self):
        report = shoulder_comparison(CollisionChecker())
        passive, active = report["passive"], report["active"]
        diagnostic = report["unguarded_reference"]["post_run"]
        self.assertLess(diagnostic["post_step_arm_torso_min_mm"], 20.)
        self.assertGreater(diagnostic["post_steps_at_or_below_20mm"], 0)
        self.assertGreater(passive["guard"]["reasons"]["arm_torso_margin"], 0)
        self.assertGreater(passive["pair_holds"], 0)
        self.assertEqual(active["pair_holds"], 0)
        self.assertEqual(active["active"]["failures"], 0)
        self.assertGreater(active["active"]["adjusted_frames"], 0)
        self.assertEqual(active["guard"]["physics_segments"], self.substeps)
        self.assertGreater(active["guard"]["sampled_arm_arm_min_mm"], 20.)
        self.assertGreater(active["guard"]["sampled_arm_torso_min_mm"], 20.)
        self.assertEqual(active["post_run"]["post_steps_at_or_below_20mm"], 0)
        self.assertLess(active["ik_mm"]["max"], .01)
        self.assertLess(active["active"]["ik_mrad"]["max"], .01)
        self.assertLess(active["substep_tracking_mm"]["max"], .2)
        self.assertLess(active["substep_tracking_mrad"]["max"], .5)
        self.assertGreater(active["min_measured_margin_rad"], passive["min_measured_margin_rad"])
        for key in ("joint_speed_rad_s", "joint_accel_rad_s2"):
            self.assertLess(active[key]["max"], passive[key]["max"])
        self.assertLess(active["active"]["nominal_step_rad"]["max"], .01)
        self.assertLessEqual(active["command_speed_rad_s"]["max"], MAX_SPEED + 1e-9)
        self.assertLessEqual(active["command_accel_rad_s2"]["max"], MAX_ACCEL + 1e-9)
        self.assertLess(active["speed_fraction"]["max"], 1.)
        self.assertLess(active["effort_fraction"]["max"], 1.)
        for key in ("max_nominal_return_delta_rad", "max_measured_return_delta_rad"):
            self.assertLess(active["post_run"][key], 1e-5)
        self.assertAlmostEqual(active["post_run"]["max_nominal_return_delta_rad"],
                               active["active"]["max_return_axis_delta_rad"])

    def test_three_continuous_cycles_recover_the_original_posture(self):
        result = run(initial=right_shoulder(0.), trajectory=right_shoulder,
                     active=True, cycles=3)
        self.assertEqual(result["frames"], 3 * self.frames)
        self.assertEqual(result["guard"]["physics_segments"], 3 * self.substeps)
        self.assertEqual(result["pair_holds"], 0)
        self.assertEqual(result["limited_frames"], 0)
        ends = result["active"]["cycle_ends"]
        self.assertEqual([row["time_s"] for row in ends], [DURATION * n for n in (1, 2, 3)])
        for row in ends:
            self.assertLess(row["nominal_delta_rad"], 1e-6)
            self.assertLess(row["measured_delta_rad"], 1e-5)

    def test_active_rejections_hold_the_previous_pair_with_a_fresh_check(self):
        # The first proposal fails, the second crosses the nominal guard, the
        # third passes it but compensation pushes the command over the line.
        start = right_shoulder(0.)
        start[8] = .054
        near = start.copy()
        near[8] = .0552
        invalid = SimpleNamespace(q=None, reason="ik_rejected", adjusted=False)
        unsafe = SimpleNamespace(q=right_shoulder(3.), reason="clear", adjusted=True)
        edge = SimpleNamespace(q=near, reason="clear", adjusted=True)
        nonfinite = SimpleNamespace(q=np.full(14, np.nan), reason="clear", adjusted=True)
        pattern = [invalid, unsafe, edge, FloatingPointError(), nonfinite]
        outcomes = [pattern[i % len(pattern)] for i in range(self.frames)]
        rejected = sum(x is unsafe for x in outcomes)
        overcompensated = sum(x is edge for x in outcomes)
        with patch("ik.tianyi.avoidance.ActiveTrajectory.solve_pair", side_effect=outcomes):
            result = run(initial=start, active=True, trajectory=right_shoulder)
        self.assertEqual(result["pair_holds"], self.frames)
        self.assertEqual(result["active"]["failures"], self.frames - rejected - overcompensated)
        self.assertEqual(result["active"]["adjusted_frames"], 0)
        self.assertEqual(result["guard"]["nominal_rejections"], rejected)
        self.assertEqual(result["guard"]["command_rejections"], overcompensated)
        self.assertEqual(result["guard"]["hold_reviews"], self.frames)
        self.assertEqual(result["guard"]["physics_segments"], self.substeps)
        self.assertEqual(result["command_step_rad"]["max"], 0.)

    def test_seed_and_encoder_are_distinct_and_rejections_do_not_move_seed(self):
        candidate = DEMO.copy()
        candidate[0] += .0005
        valid = SimpleNamespace(q=candidate, reason="clear", adjusted=False)
        failed = SimpleNamespace(q=None, reason="ik_rejected", adjusted=False)
        with patch("ik.tianyi.avoidance.ActiveTrajectory.solve_pair",
                   side_effect=[valid] + [failed] * (self.frames - 1)) as paired:
            result = run(active=True)
        self.assertEqual(result["pair_holds"], self.frames - 1)
        first, second = paired.call_args_list[:2]
        last = paired.call_args_list[-1]
        np.testing.assert_array_equal(first.args[0], DEMO)
        np.testing.assert_array_equal(first.args[1], BODY)
        np.testing.assert_array_equal(first.kwargs["measured"], DEMO)
        self.assertEqual(first.args[2].shape, (2, 4, 4))
        np.testing.assert_array_equal(second.args[0], candidate)
        np.testing.assert_array_equal(last.args[0], candidate)
        self.assertGreater(np.max(np.abs(second.kwargs["measured"] - candidate)), 1e-6)
        self.assertGreater(np.max(np.abs(second.kwargs["measured"] - DEMO)), 1e-6)

    def test_unsafe_initial_state_aborts_before_simulation(self):
        with patch.object(Simulation, "step") as step:
            with self.assertRaisesRegex(RuntimeError, "hold previous command"):
                run(active=True, initial=right_shoulder(3.), trajectory=right_shoulder)
            step.assert_not_called()
