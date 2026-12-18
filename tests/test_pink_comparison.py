"""Audit Pink evidence offline and exercise the optional pin-pink solver."""

import json
import unittest
from importlib.metadata import PackageNotFoundError, version
from unittest.mock import patch

import numpy as np

from ik.tianyi import refine as ref
from ik.tianyi.tianxing_ik import TianxingArmIK

try:
    version("pin-pink")
    version("daqp")
except PackageNotFoundError:
    comparison = None
else:
    from ik.tianyi import compare_pink as comparison


class PinkEvidenceTests(unittest.TestCase):
    def test_identical_requests_and_consistent_counts(self):
        evidence = ref.ROOT / "evidence"
        reference = json.loads((evidence / "tianyi.json").read_text(encoding="utf-8"))
        report = json.loads((evidence / "pink.json").read_text(encoding="utf-8"))
        self.assertEqual(report["requests_sha256"], reference["requests_sha256"])
        self.assertEqual(report["rng_seed"], reference["rng_seed"])
        self.assertEqual(report["sha256_lf"]["tianxing.urdf"], reference["sha256"]["tianxing.urdf"])
        for field in ("acceptance", "small_step", "jump_if_max_axis_change_above_rad"):
            self.assertEqual(report["evaluation"][field], reference["evaluation"][field])
        method = report["methods"]["single"]
        total = method["all"]
        self.assertFalse(method["multistart"])
        self.assertEqual(total["n"], 2 * len(ref.CASES) * ref.N_PER_GROUP)
        self.assertEqual(total["accepted"] + total["failed"], total["n"])
        self.assertEqual(total["failed"], len(method["failures"]))
        self.assertEqual(total["small_jumps"], len(method["small_jump_cases"]))
        self.assertLessEqual(total["qp_steps"]["max"], report["settings"]["max_qp_steps_per_start"])
        for part in ("by_side", "by_group"):
            for key in ("n", "accepted", "failed", "small_jumps", "margin_below_0.05_rad"):
                self.assertEqual(sum(group[key] for group in method[part].values()), total[key])


@unittest.skipIf(comparison is None, "install requirements-pink.txt for Pink solver tests")
class PinkArmTests(unittest.TestCase):
    def test_reduced_frame_matches_full_fk_for_different_goals_and_seeds(self):
        rng = np.random.default_rng(624)
        for side in ("left", "right"):
            arm = TianxingArmIK(side, ref.URDF)
            solver = comparison.PinkArm(arm)
            self.assertEqual(solver.config.model.nv, 7)
            for _ in range(8):
                torso = rng.uniform([-.2, -.25, -.72, -.85], [.45, .60, .24, .85])
                goal, seed = rng.uniform(arm.lower, arm.upper, (2, 7))
                target = ref._fk(arm, goal, torso)[0]
                solver.reset(seed, torso, target)
                np.testing.assert_array_equal(solver.config.q, seed)
                np.testing.assert_array_equal(solver.posture.target_q, seed)
                solver.config.update(goal)
                np.testing.assert_allclose(solver.frame.compute_error(solver.config), 0., atol=1e-12)

    def test_pose_solution_with_seed_on_limit_and_nonzero_torso(self):
        torso = np.array([.18, .23, -.27, .41])
        for side in ("left", "right"):
            arm = TianxingArmIK(side, ref.URDF)
            solver = comparison.PinkArm(arm)
            seed = arm.mid.copy()
            seed[0] = arm.lower[0]
            goal = seed + [.09, .04, .03, -.06, .02, -.04, .05]
            target = ref._fk(arm, goal, torso)[0]
            args = seed, torso, target
            saved = [v.copy() for v in args]
            q, steps = solver.solve(*args)
            self.assertGreaterEqual(steps, 1)
            self.assertLessEqual(steps, comparison.MAX_STEPS)
            self.assertTrue(ref._in_limits(q, arm.lower, arm.upper))
            dp, dr = ref._error(ref._fk(arm, q, torso)[0], target)
            self.assertLessEqual(dp, ref.POS_TOL)
            self.assertLessEqual(dr, ref.ROT_TOL)
            for before, after in zip(saved, args):
                np.testing.assert_array_equal(before, after)

    def test_failed_qp_does_not_retry_or_reuse_previous_result(self):
        arm = TianxingArmIK("left", ref.URDF)
        solver = comparison.PinkArm(arm)
        torso = np.zeros(4)
        target = ref._fk(arm, arm.mid + .03, torso)[0]
        self.assertIsNotNone(solver.solve(arm.mid, torso, target)[0])
        failure = comparison.NoSolutionFound(None, None)
        with patch.object(comparison.pink, "solve_ik", side_effect=failure) as solve:
            self.assertEqual(solver.solve(arm.mid, torso, target), (None, 1))
            solve.assert_called_once()


if __name__ == "__main__":
    unittest.main()
