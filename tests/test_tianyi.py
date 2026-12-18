"""Offline checks of TY2 refinement, continuity and the paired benchmark."""

import unittest
from unittest.mock import patch

import numpy as np
import pinocchio as pin

from ik.tianyi.tianxing_ik import TORSO_JOINTS, TianxingArmIK
from ik.tianyi import refine as ik


class TianyiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms = [TianxingArmIK(side, ik.URDF) for side in ("left", "right")]
        cls.torso = np.array([0.19, 0.42, -0.39, 0.55])

    def target(self, arm, q):
        # Deliberately use the original, full Pinocchio chain for these tests.
        return arm.forward(q, dict(zip(TORSO_JOINTS, self.torso)))

    def assert_solution(self, arm, q, target, dp=ik.POS_TOL, dr=ik.ROT_TOL):
        self.assertIsNotNone(q)
        self.assertEqual(q.shape, (7,))
        self.assertTrue(np.all((arm.lower <= q) & (q <= arm.upper)))
        pose = self.target(arm, q)
        self.assertLessEqual(np.linalg.norm(target[:3, 3] - pose[:3, 3]), dp)
        self.assertLessEqual(np.linalg.norm(pin.log3(pose[:3, :3].T @ target[:3, :3])), dr)

    def test_nontrivial_seed_refinement_and_input_immutability(self):
        for arm in self.arms:
            with self.subTest(side=arm.side):
                goal = arm.mid + [.07, -.18, -.12, -.25, .31, .22, -.19]
                seed = goal + [.11, -.05, .16, -.08, .04, -.13, -.07]
                target = self.target(arm, goal)
                inputs = [seed, self.torso.copy(), target]
                saved = [v.copy() for v in inputs]
                q = ik.solve(arm, *inputs)
                self.assert_solution(arm, q, target, 1e-6, 5e-6)
                for before, after in zip(saved, inputs):
                    np.testing.assert_array_equal(before, after)

    def test_microstep_near_limit_and_straight_elbow(self):
        for arm in self.arms:
            for j in range(7):
                with self.subTest(side=arm.side, axis=j):
                    seed = arm.mid.copy()
                    seed[3] = -.003
                    seed[j] = arm.lower[j] + .012
                    target = self.target(arm, seed + [.005, .003, .004, -.006, .002, -.003, .001])
                    q = ik.solve(arm, seed, self.torso, target)
                    self.assert_solution(arm, q, target)
                    self.assertLessEqual(np.max(np.abs(q - seed)), ik.SMALL_JOINT + 1e-12)

    def test_microstep_rejects_an_invalid_candidate_even_if_solver_fk_claims_success(self):
        arm = self.arms[0]
        seed = arm.mid.copy()
        target = self.target(arm, seed + .006)
        with patch.object(arm, "_forward", return_value=target), \
             patch.object(ik, "_refine", return_value=seed), \
             patch.object(arm, "solve", side_effect=AssertionError("unexpected branch search")):
            self.assertIsNone(ik.solve(arm, seed, self.torso, target))

    def test_microstep_rejects_accurate_but_distant_branch(self):
        arm = self.arms[0]
        seed = arm.mid.copy()
        seed[0] = arm.lower[0] + .012
        target = self.target(arm, seed + .005)
        # Alternate branch observed in the original LM search for this pose.
        alternate = np.array([1.40071625, .95810152, 2.78178953, -1.14765633,
                              1.45783296, -.57158392, .54193896])
        self.assert_solution(arm, alternate, target)
        self.assertGreater(np.max(np.abs(alternate - seed)), 4.)
        with patch.object(ik, "_refine", return_value=alternate):
            self.assertIsNone(ik.solve(arm, seed, self.torso, target))

    def test_wrong_shapes_invalid_state_and_bad_transforms(self):
        arm = self.arms[0]
        seed = arm.mid
        target = self.target(arm, seed)
        reflected = target.copy()
        reflected[:3, 1] *= -1
        for args in [
            (seed[:-1], self.torso, target),
            (arm.upper + .001, self.torso, target),
            (seed, self.torso[:-1], target),
            (seed, arm.model.lowerPositionLimit[arm.torso_indices] - 1e-5, target),
            (seed * np.nan, self.torso, target),
            (seed, self.torso, target[:3]),
            (seed, self.torso, reflected),
            (seed, self.torso, np.full((4, 4), np.nan)),
        ]:
            with self.subTest(inputs=args):
                self.assertIsNone(ik.solve(arm, *args))

    def test_trivial_pose_and_unreachable_pose(self):
        for arm in self.arms:
            seed = arm.mid.copy()
            target = self.target(arm, seed)
            q = ik.solve(arm, seed, self.torso, target)
            np.testing.assert_array_equal(q, seed)
            self.assertFalse(np.shares_memory(q, seed))
            target[1, 3] += 5
            self.assertIsNone(ik.solve(arm, seed, self.torso, target))
            # Inside the coarse shoulder sphere, but identity orientation
            # forces the wrist above the TCP by 84.799 mm and out of reach.
            # This exercises failed multi-start attempts, not just the bound.
            _, shoulder, reach = ik._fk(arm, seed, self.torso)
            impossible = np.eye(4)
            impossible[:3, 3] = shoulder + [reach - .005, 0, 0]
            self.assertIsNone(ik.solve(arm, seed, self.torso, impossible))

    def test_independent_urdf_fk_matches_both_full_chains(self):
        rng = np.random.default_rng(4179)
        for arm in self.arms:
            for _ in range(12):
                q = rng.uniform(arm.lower, arm.upper)
                computed, _, _ = ik._fk(arm, q, self.torso)
                np.testing.assert_allclose(computed, self.target(arm, q), atol=1e-12, rtol=0)

    def test_benchmark_uses_legal_inputs_and_nonzero_torso(self):
        rng = np.random.default_rng(ik.RNG_SEED)
        for arm in self.arms:
            rows = list(ik._samples(arm, rng))
            self.assertGreaterEqual(len(rows), 100)
            self.assertEqual(set(r[0] for r in rows), set(ik.CASES))
            for kind, _, seed, torso, target in rows:
                self.assertTrue(ik._in_limits(seed, arm.lower, arm.upper))
                self.assertTrue(np.all(torso != 0))
                self.assertFalse(arm._torso_command_limit_violations(torso))
                if kind == "micro":
                    dp, dr = ik._error(ik._fk(arm, seed, torso)[0], target)
                    self.assertLessEqual(dp, ik.SMALL_POS)
                    self.assertLessEqual(dr, ik.SMALL_ROT)
