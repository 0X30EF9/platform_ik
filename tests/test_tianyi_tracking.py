import unittest
from unittest.mock import patch

from ik.tianyi.tracking import run


class TrackingTests(unittest.TestCase):
    def test_refined_trajectory_completes(self):
        metrics = run()
        self.assertEqual(metrics["pair_holds"], 0)
        self.assertEqual(metrics["frames"], 300)
        self.assertEqual(metrics["simulation_s"], 6.)
        self.assertLess(metrics["command_step_rad"]["max"], .01)
        self.assertLess(metrics["ik_mm"]["max"], .01)
        self.assertLess(metrics["tracking_mm"]["p95"], 3.1)

    def test_one_bad_arm_holds_both(self):
        with patch("ik.tianyi.tracking.solve", side_effect=lambda a, s, b, t: None if a.side == "left" else s + .01):
            metrics = run()
        self.assertEqual(metrics["pair_holds"], 300)
        self.assertEqual(metrics["command_step_rad"]["max"], 0.)
        self.assertGreater(metrics["tracking_mm"]["max"], 100.)
