"""Motion budget, FK and joint clearance regressions for the TY2 variant."""
from pathlib import Path
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

from ik.tianyi import refine as ik
from ik.tianyi.tianxing_ik import TianxingArmIK
from ik.tianyi.validate_margin import POSTURES, TORSO, paths


class MarginTests(unittest.TestCase):
    def test_bounded_maximin_step_against_linear_program(self):
        # Independent 2-variable LP: choose alpha and minimum margin m.
        rng = np.random.default_rng(874)
        for i in range(48):
            arm = TianxingArmIK(("left", "right")[i % 2])
            q = rng.uniform(arm.lower, arm.upper)
            q[i % 7] = arm.upper[i % 7] - .008
            axis = rng.normal(size=7)
            axis[(i + 1) % 7] = 0.
            axis /= np.linalg.norm(axis)
            lo = np.maximum(arm.lower, q - rng.uniform(0., .1, 7))
            hi = np.minimum(arm.upper, q + rng.uniform(0., .1, 7))
            delta = ik._null_move(q, axis, arm.lower, arm.upper, lo, hi, .18)
            direction = np.r_[axis, -axis]
            constraints = np.column_stack([np.tile(direction, 2), np.repeat([1., 0.], 14)])
            bounds = np.r_[arm.upper - q, q - arm.lower, hi - q, q - lo]
            result = linprog([0, -1], A_ub=constraints, b_ub=bounds,
                             bounds=[(-.18, .18), (0., ik.MARGIN_TARGET)], method="highs")
            self.assertTrue(result.success)
            self.assertTrue(ik._in_limits(q + delta, lo - 1e-11, hi + 1e-11))
            self.assertAlmostEqual(min(ik.MARGIN_TARGET, arm._limit_margin(q + delta)),
                                   -result.fun, places=8)
            flipped = ik._null_move(q, -axis, arm.lower, arm.upper, lo, hi, .18)
            np.testing.assert_allclose(delta, flipped, atol=1e-11, rtol=0)

    def test_ties_fixed_joint_and_stationary_seed(self):
        q = np.zeros(7)
        lo, hi = q - .02, q + .02
        for axis in (q, np.ones(7), np.eye(7)[0]):
            np.testing.assert_array_equal(ik._null_move(q, axis, lo, hi, lo, hi, .1), q)
        for side, home in POSTURES.items():
            arm = TianxingArmIK(side)
            seed = np.array(home)
            seed[0] = arm.lower[0] + .001
            goal = arm.forward(seed, dict(zip(ik.TORSO, TORSO)))
            np.testing.assert_array_equal(ik.solve(arm, seed, TORSO, goal), seed)

    def test_svd_failure_preserves_valid_pose(self):
        arm, _, seed, targets = next(paths())
        expected = ik.solve_pose(arm, seed, TORSO, targets[3])
        self.assertLess(arm._limit_margin(expected), ik.MARGIN_TARGET)
        with patch.object(np.linalg, "svd", side_effect=np.linalg.LinAlgError) as svd:
            actual = ik.solve(arm, seed, TORSO, targets[3])
            self.assertTrue(svd.called)
        np.testing.assert_array_equal(expected, actual)

    def test_improvement_checked_against_same_input(self):
        improved = 0
        for arm, _, seed, targets in paths():
            for goal in targets[2:10:3]:
                prior = ik.solve_pose(arm, seed, TORSO, goal)
                new = ik.solve(arm, seed, TORSO, goal)
                self.assertIsNotNone(new)
                self.assertGreaterEqual(arm._limit_margin(new), arm._limit_margin(prior) - 1e-12)
                improved += int(arm._limit_margin(new) > arm._limit_margin(prior) + 1e-7)
                before = max(abs(prior - seed))
                self.assertLessEqual(max(abs(new - seed)), max(before, min(.005, 1.4*before)) + 1e-10)
                measured = arm.forward(new, dict(zip(ik.TORSO, TORSO)))
                dp, dr = ik._error(measured, goal)
                self.assertLess(dp, 1.01e-6)
                self.assertLess(dr, 5.01e-6)
                seed = new
        self.assertGreater(improved, 25)

    def test_distant_goal_can_recover_without_relaxing_acceptance(self):
        arm = TianxingArmIK("left")
        _, _, seed, body, goal = next(
            row for row in ik._samples(arm, np.random.default_rng(8675309))
            if row[:2] == ("independent_seed", 12)
        )
        result = ik.solve(arm, seed, body, goal)
        self.assertIsNotNone(result)
        self.assertTrue(ik._in_limits(result, arm.lower, arm.upper))
        dp, dr = ik._error(ik._fk(arm, result, body)[0], goal)
        self.assertLessEqual(dp, ik.POS_TOL)
        self.assertLessEqual(dr, ik.ROT_TOL)

    def test_recorded_paired_and_continuous_checks(self):
        report = json.loads((Path(__file__).parents[1] / "evidence/limits.json").read_text("utf8"))
        paired = report["paired"]
        self.assertFalse(paired["lost_success_margin_precision_or_small_step"])
        self.assertGreater(paired["improved_margin_count"], 0)
        self.assertFalse(report["fresh"]["lost_success_margin_precision_or_small_step"])
        for part in (paired["all"], report["fresh"]["all"], report["sweep"], report["randomised_sweep"]):
            old, new = part["before_margin"], part["refined"]
            self.assertGreaterEqual(new["accepted"], old["accepted"])
            self.assertLess(new["margin_below_0.05_rad"], old["margin_below_0.05_rad"])
            self.assertGreater(new["margin_p05_rad"], old["margin_p05_rad"])
            if "holds" in new:
                self.assertFalse(new["holds"])
                self.assertEqual(new["jumps_over_0.15_rad"], 0)
                self.assertLess(new["step_rad"]["max"], .01)
