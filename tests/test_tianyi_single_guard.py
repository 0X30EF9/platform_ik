"""Single-arm checks against the approximate TY2 upper torso, offline only."""
import unittest
from unittest.mock import patch

import numpy as np

from ik.tianyi.collision import ArmChecker, CollisionChecker
from ik.tianyi.guard import _arm_loss, review_arm_segment


class SingleGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dual = CollisionChecker()
        cls.arms = (ArmChecker("left"), ArmChecker("right"))
        cls.torso = np.array([.19, .42, -.39, .55])

    def test_selected_arm_matches_all_its_dual_torso_pairs(self):
        rng = np.random.default_rng(818)
        for _ in range(32):
            q = rng.uniform(self.dual._lo[:14], self.dual._hi[:14])
            report = self.dual.check(q, self.torso)
            distances = dict(zip(self.dual.pairs["arm_torso"],
                                 (r.min_distance for r in self.dual._body.data.distanceResults)))
            hits = []
            for ck, arm in zip(self.arms, np.split(q, 2)):
                hit = ck.check(arm, self.torso)
                hits.append(hit)
                self.assertEqual(ck.urdf_sha256, self.dual.urdf_sha256)
                self.assertEqual(len(ck.pairs), 36)
                self.assertIn(hit.geometries, ck.pairs)
                expected = [distances[pair] for pair in ck.pairs]
                np.testing.assert_allclose(ck._distances(), expected, rtol=0, atol=1e-12)
                self.assertAlmostEqual(hit.distance_m, min(expected))
                self.assertAlmostEqual(hit.distance_m, ck.check(arm).distance_m)
            self.assertAlmostEqual(report.arm_torso.distance_m, min(h.distance_m for h in hits))

    def test_no_hidden_opposite_arm_or_arm_arm_assumption(self):
        # The two forearms overlap when combined. In isolation both clear the torso.
        q = np.array([-1.57, 0., -1.57, -1.57, 0., 0., 0.])
        mirror = q * [1, -1, -1, 1, -1, 1, -1]
        self.assertLess(self.dual.check(np.r_[q, mirror]).arm_arm.distance_m, 0)
        for ck, arm in zip(self.arms, (q, mirror)):
            result = review_arm_segment(ck, arm, arm)
            self.assertTrue(result.accepted)
            self.assertEqual((result.checks, result.reason), (1, "clear"))

    def test_off_centre_overlap_and_insufficient_budget(self):
        for ck, sign in zip(self.arms, (1, -1)):
            a = np.array([-.6, 0., -1.57 * sign, -1.57, 0., 0., 0.])
            b = a.copy()
            b[0] = 1.8
            for q in (a, (a + b) / 2, b):
                self.assertGreater(ck.check(q).distance_m, .020)
            result = review_arm_segment(ck, a, b, self.torso)
            self.assertFalse(result.accepted)
            self.assertEqual(result.reason, "arm_torso_overlap")
            self.assertEqual(result.fraction, .25)
            self.assertLess(result.worst.distance_m, -.12)
            limited = review_arm_segment(ck, a, b, self.torso, max_checks=3)
            self.assertFalse(limited.accepted)
            self.assertEqual((limited.reason, limited.checks), ("unresolved", 3))

    def test_near_shoulder_clearance_on_both_sides_of_twenty_mm(self):
        for ck, sign in zip(self.arms, (1, -1)):
            a = np.array([-.4, -.055 * sign, 0., 0., 0., 0., 0.])
            b = a.copy()
            b[0] = 1.2
            clear = review_arm_segment(ck, a, b, max_checks=128)
            self.assertTrue(clear.accepted)
            self.assertTrue(.020 < clear.worst.distance_m < .02005)
            # Changing roll by just 1 mrad crosses the threshold between samples.
            a[1] = b[1] = -.056 * sign
            for q in (a, (a + b) / 2, b):
                self.assertGreater(ck.check(q).distance_m, .020)
            rejected = review_arm_segment(ck, a, b)
            self.assertFalse(rejected.accepted)
            self.assertEqual(rejected.reason, "arm_torso_margin")
            self.assertTrue(.01995 < rejected.worst.distance_m < .020)

    def test_random_pair_bounds_and_dense_segment_comparison(self):
        rng = np.random.default_rng(29434)
        for ck, sign in zip(self.arms, (1, -1)):
            lo, hi = ck._lo[:7], ck._hi[:7]
            for i in range(64):
                if i < 32:
                    a, b = rng.uniform(lo, hi, (2, 7))
                elif i < 48:
                    a = rng.uniform(lo, hi)
                    b = np.clip(a + rng.uniform(-.12, .12, 7), lo, hi)
                else:
                    a, b = rng.uniform(-.25, .25, (2, 7))
                    a[0], b[0] = -rng.uniform(.15, 1.4), rng.uniform(.15, 1.4)
                    a[1] = b[1] = sign * rng.uniform(-.060, -.054)
                result = review_arm_segment(ck, a, b)
                samples = np.linspace(a, b, 257)
                dense = min(ck.check(q).distance_m for q in samples)
                if result.accepted:
                    self.assertGreater(dense, .020)
                if dense <= .020:
                    self.assertIn(result.reason, ("arm_torso_overlap", "arm_torso_margin",
                                                  "unresolved"))
                # Exercise each bound on a short interval. The nearest pair
                # can change between endpoints, so comparing only minima is insufficient.
                if ck.check(a).distance_m <= .020:
                    continue
                first = ck._distances()
                if ck.check(samples[8]).distance_m <= .020:
                    continue
                bound = np.minimum(first, ck._distances()) - _arm_loss(ck, samples[8] - a, .020)
                for q in samples[1:8]:
                    ck.check(q)
                    self.assertTrue(np.all(ck._distances() >= bound - 1e-11))

    def test_reject_invalid_state_limits_and_bad_profile(self):
        with self.assertRaises(ValueError):
            ArmChecker("both")
        ck = self.arms[1]
        q = np.zeros(7)
        for end, torso in [(np.zeros(14), None), (np.zeros((7, 1)), None),
                           (q, np.full(4, np.nan)), (q, [0., 0., 0., 4.]),
                           (q, [0.]), (np.full(7, np.inf), None), (ck._hi[:7] + .001, None)]:
            with self.assertRaises(ValueError):
                ck.check(end, torso)
            self.assertEqual(review_arm_segment(ck, q, end, torso).reason, "invalid")
        for opts in ({"max_checks": 1}, {"clearance_m": np.nan}, {"clearance_m": -1.}):
            with self.assertRaises(ValueError):
                review_arm_segment(ck, q, q, **opts)
        with patch.object(ck, "_distances", return_value=np.full(36, np.nan)):
            self.assertEqual(review_arm_segment(ck, q, q + .001).reason, "invalid")
