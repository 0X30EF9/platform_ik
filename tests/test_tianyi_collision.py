"""Offline signed clearances for TY2 upper-body capsule approximations."""
import unittest

import numpy as np

from ik.tianyi.collision import CollisionChecker
from ik.tianyi.refine import _fk
from ik.tianyi.tianxing_ik import TianxingArmIK


def _inward(elbow):
    left = np.array([-1.57, 0., -1.57, elbow, 0., 0., 0.])
    return np.concatenate((left, left * [1, -1, -1, 1, -1, 1, -1]))


class CollisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = CollisionChecker()
        cls.arms = [TianxingArmIK(side) for side in ("left", "right")]
        cls.body = np.array([.19, .42, -.39, .55])

    def test_all_opposite_pairs_but_no_chest_socket_overlap(self):
        pairs = self.checker.pairs
        self.assertEqual(len(set(pairs["arm_arm"])), 11 * 11)
        self.assertEqual(len(set(pairs["arm_torso"])), 2 * 9 * 4)
        for a, b in pairs["arm_torso"]:
            self.assertFalse(a.endswith(("/socket", "/mount")))
            self.assertTrue(b.startswith("waist_yaw_link/"))
        result = self.checker.check(np.zeros(14))
        # Nearest opposite-arm shapes are the two shoulder mounting bosses.
        self.assertAlmostEqual(result.arm_arm.distance_m, 2 * (.14539 - .064))
        self.assertGreater(result.arm_torso.distance_m, .020)

    def test_palm_distance_against_independent_fixed_tcp_fk(self):
        for elbow in (-.4, -.46):
            with self.subTest(elbow=elbow):
                q = _inward(elbow)
                pair = self.checker.check(q, self.body).arm_arm
                self.assertEqual(pair.links, ("left_tcp_link", "right_tcp_link"))
                # Both closest points are distal ends in these two poses.
                left = _fk(self.arms[0], q[:7], self.body)[0]
                right = _fk(self.arms[1], q[7:], self.body)[0]
                palms = left @ [0, 0, -.0711, 1] - right @ [0, 0, -.0708, 1]
                self.assertAlmostEqual(pair.distance_m, np.linalg.norm(palms) - .090, places=10)
                self.assertGreater(np.linalg.norm(left[:3, 3] - right[:3, 3]), .110)
                if elbow == -.4:
                    self.assertTrue(0 < pair.distance_m < .020)
                else:
                    self.assertLess(pair.distance_m, 0)

    def test_crossed_wrist_and_forearm_then_recovery(self):
        for angle, link, radius in [(-.76, "wrist_roll", .032), (-1.57, "elbow_yaw", .043)]:
            with self.subTest(link=link):
                result = self.checker.check(_inward(angle))
                self.assertEqual(result.arm_arm.links, (f"{link}_l_link", f"{link}_r_link"))
                self.assertAlmostEqual(result.arm_arm.distance_m, -2 * radius)
                self.assertGreater(result.arm_torso.distance_m, .020)
        self.assertGreater(self.checker.check(np.zeros(14)).arm_arm.distance_m, .020)

    def test_each_torso_region_from_either_side(self):
        poses = {
            "waist": [0., 0., -1.57, -1.5, 0., 1., 0.],
            "chest": [0., 0., -.9, -2.58, 0., 0., 0.],
            "shoulders": [0., 0., -1.57, -2.58, 0., -.5, 0.],
            "neck": [-1., 0., -.9, -2.4, 0., -.5, 0.],
        }
        for part, left in poses.items():
            right = np.array(left) * [1, -1, -1, 1, -1, 1, -1]
            for arm, q in zip(self.arms, (np.r_[left, np.zeros(7)], np.r_[np.zeros(7), right])):
                with self.subTest(part=part, side=arm.side):
                    result = self.checker.check(q, self.body)
                    self.assertLess(result.arm_torso.distance_m, -.02)
                    a, b = result.arm_torso.geometries
                    self.assertTrue(f"_{arm.side[0]}_link/" in a or a.startswith(arm.side))
                    self.assertEqual(b, f"waist_yaw_link/{part}")
                    self.assertGreater(result.arm_arm.distance_m, .020)

    def test_simultaneous_overlaps_are_reported_separately(self):
        q = np.zeros(14)
        q[2:4] = -1.57
        result = self.checker.check(q)
        self.assertLess(result.arm_arm.distance_m, -.03)
        self.assertLess(result.arm_torso.distance_m, -.12)

    def test_common_rigid_motion_and_missing_torso_do_not_change_distances(self):
        rng = np.random.default_rng(458)
        for _ in range(15):
            q = np.concatenate([rng.uniform(a.lower, a.upper) for a in self.arms])
            torso = self.body.copy()
            saved = q.copy()
            world = self.checker.check(q, torso)
            relative = self.checker.check(q)
            for group, pairs in self.checker.pairs.items():
                measured, local = getattr(world, group), getattr(relative, group)
                self.assertIn(measured.geometries, pairs)
                self.assertAlmostEqual(measured.distance_m, local.distance_m, places=10)
            np.testing.assert_array_equal(q, saved)
            np.testing.assert_array_equal(torso, self.body)

    def test_reject_bad_shapes_and_report_all_nonfinite_and_out_of_bounds_joints(self):
        for q, torso in [(np.zeros((2, 7)), None), (np.zeros(13), self.body),
                         (np.zeros(14), self.body[:3]), (np.zeros(14), np.zeros((4, 1)))]:
            with self.assertRaises(ValueError):
                self.checker.check(q, torso)
        q = np.concatenate([a.upper for a in self.arms])
        self.checker.check(q, self.body)
        q[0] += 1e-5
        q[4] = np.nan
        q[-1] += 1e-4
        with self.assertRaises(ValueError) as caught:
            self.checker.check(q, [0., np.inf, 0., 4.])
        for name in ("shoulder_pitch_l", "elbow_yaw_l", "wrist_roll_r",
                     "second_leg_pitch", "waist_yaw"):
            self.assertIn(name + "_joint", str(caught.exception))
