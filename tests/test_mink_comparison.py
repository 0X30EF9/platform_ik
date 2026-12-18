"""Optional Mink tests. Use requirements-compare.txt for the solver checks."""

import json
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from ik.tianyi import refine as ref
from ik.tianyi.tianxing_ik import TianxingArmIK

HAS_MINK = find_spec("mink") is not None
if HAS_MINK:
    from ik.tianyi import compare_mink as comparison


class PairedEvidenceTests(unittest.TestCase):
    def test_identical_requests_and_consistent_counts(self):
        evidence = ref.ROOT / "evidence"
        reference = json.loads((evidence / "tianyi.json").read_text(encoding="utf-8"))
        report = json.loads((evidence / "mink.json").read_text(encoding="utf-8"))
        self.assertEqual(report["requests_sha256"], reference["requests_sha256"])
        for field in ("acceptance", "small_step", "jump_if_max_axis_change_above_rad"):
            self.assertEqual(report["evaluation"][field], reference["evaluation"][field])
        for name, method in report["methods"].items():
            with self.subTest(name=name):
                total = method["all"]
                self.assertEqual(total["n"], 2 * len(ref.CASES) * ref.N_PER_GROUP)
                self.assertEqual(total["accepted"] + len(method["failures"]), total["n"])
                self.assertEqual(total["small_jumps"], len(method["small_jump_cases"]))
                self.assertLessEqual(total["small_jumps"], total["small_accepted"])
                if method["min_margin_rad"] >= .05:
                    self.assertEqual(total["margin_below_0.05_rad"], 0)
                if not method["multistart"]:
                    self.assertEqual(total["restarted"], 0)
                for part in ("by_group", "by_side"):
                    for key in ("n", "accepted", "small_jumps", "margin_below_0.05_rad"):
                        self.assertEqual(sum(g[key] for g in method[part].values()), total[key])


@unittest.skipUnless(HAS_MINK, "install requirements-compare.txt for Mink solver tests")
class MinkTests(unittest.TestCase):
    def test_each_tcp_with_changing_torso_and_frozen_opposite_arm(self):
        torso = np.array([.15, .21, -.23, .43])
        for side in ("left", "right"):
            arm = TianxingArmIK(side, ref.URDF)
            solver = comparison.MinkArm(arm)
            for pose in (torso, -torso):
                with self.subTest(side=side, torso=pose):
                    seed = arm.mid.copy()
                    goal = seed + [.15, .11, .08, -.13, .07, -.07, -.14]
                    target = arm.forward(goal, dict(zip(ref.TORSO, pose)))
                    q, steps, attempts = solver.solve(seed, pose, target)
                    self.assertEqual(attempts, 1)
                    self.assertLessEqual(steps, comparison.MAX_STEPS)
                    self.assertTrue(ref._in_limits(q, arm.lower, arm.upper))
                    dp, dr = ref._error(ref._fk(arm, q, pose)[0], target)
                    self.assertLessEqual(dp, ref.POS_TOL)
                    self.assertLessEqual(dr, ref.ROT_TOL)
                    np.testing.assert_array_equal(seed, arm.mid)
                    fixed = solver.config.q[7:] if side == "left" else solver.config.q[:7]
                    np.testing.assert_allclose(fixed, 0., atol=1e-12)

    def test_hard_margin_preserves_request_seed(self):
        arm = TianxingArmIK("left", ref.URDF)
        solver = comparison.MinkArm(arm, comparison.MARGIN)
        seed = arm.mid.copy()
        seed[0] = arm.lower[0]
        goal = seed.copy()
        goal[0] += .08
        torso = np.zeros(4)
        target = ref._fk(arm, goal, torso)[0]
        q, _, _ = solver.solve(seed, torso, target)
        np.testing.assert_array_equal(solver.sim.data.qpos[:7], seed)
        self.assertGreaterEqual(np.minimum(q - arm.lower, arm.upper - q).min(), comparison.MARGIN)
        dp, dr = ref._error(ref._fk(arm, q, torso)[0], target)
        self.assertLessEqual(dp, ref.POS_TOL)
        self.assertLessEqual(dr, ref.ROT_TOL)

    def test_no_qp_solution_counts_each_start_and_returns_no_pose(self):
        arm = TianxingArmIK("right", ref.URDF)
        solver = comparison.MinkArm(arm)
        seed = arm.mid.copy()
        torso = np.zeros(4)
        target = ref._fk(arm, seed + .01, torso)[0]
        failure = comparison.mink.NoSolutionFound("daqp")
        with patch.object(comparison.mink, "solve_ik", side_effect=failure):
            result = solver.solve(seed, torso, target, arm._extra_seeds[:2])
        self.assertEqual(result, (None, 3, 3))
        np.testing.assert_array_equal(solver.posture.target_q[7:], seed)
        np.testing.assert_array_equal(solver.config.q[7:], arm._extra_seeds[1])


if __name__ == "__main__":
    unittest.main()
