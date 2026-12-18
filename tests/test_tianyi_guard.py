"""Regression tests for joint-linear paths with misleading endpoints."""
import unittest

import numpy as np

from ik.tianyi.collision import CollisionChecker
from ik.tianyi.guard import review_segment


class SegmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = CollisionChecker()

    def test_quarter_path_collision_escapes_endpoint_and_midpoint_sampling(self):
        mid = np.array([-1.57, 0, -1.57, -1.57, 0, 0, 0, -1.57, 0, 1.57, -1.57, 0, 0, 0])
        delta = np.zeros(14)
        delta[[0, 7]] = [.30, -.30]
        start = np.array([-.6, 0, -1.57, -1.57, 0, 0, 0, 0, -1.18, 0, -1.3, 0, -.13, .18])
        end = start.copy()
        end[0] = 1.8
        for a, b, expected in ((mid - delta, mid + 3 * delta, "arm_arm_overlap"),
                               (start, end, "arm_torso_overlap")):
            for q in a, (a + b) / 2, b:
                self.assertTrue(review_segment(self.checker, q, q).accepted)
            decision = review_segment(self.checker, a, b)
            self.assertFalse(decision.accepted)
            self.assertEqual(decision.reason, expected)
            self.assertEqual(decision.fraction, .25)
            self.assertEqual(decision.checks, 4)
            limited = review_segment(self.checker, a, b, max_checks=3)
            self.assertFalse(limited.accepted)
            self.assertEqual(limited.reason, "unresolved")

    def test_static_margin_or_invalid_input_rejects_whole_pair(self):
        q = np.zeros(14)
        self.assertEqual(review_segment(self.checker, q, q).checks, 1)
        for x in [[np.nan] * 14, np.ones(14) * 10, np.zeros(7), None]:
            self.assertEqual(review_segment(self.checker, q, x).reason, "invalid")
        self.assertEqual(review_segment(self.checker, q, q, clearance_m=.025).reason,
                         "arm_torso_margin")
        for kw in ({"clearance_m": np.nan}, {"clearance_m": -1}, {"max_checks": 1}):
            with self.assertRaises(ValueError):
                review_segment(self.checker, q, q, **kw)

    def test_clear_path_reports_two_distinct_minima(self):
        a = np.zeros(14)
        b = a + .003
        result = review_segment(self.checker, a, b)
        self.assertTrue(result.accepted)
        self.assertTrue(all(0 < v < .8 for v in self.checker.travel_bounds))
        for group in ("arm_arm", "arm_torso"):
            for q in a, b:
                self.assertLessEqual(getattr(result.sampled_minima, group).distance_m,
                                     getattr(self.checker.check(q), group).distance_m)
